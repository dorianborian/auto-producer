"""
CamBot bring-up test: verifies one CamBot's OpenCV ball tracking and PCA9685
servo control in isolation, before a full system hardware test. Talks
directly to the real camera + ESP32 serial link -- it does not use the
engine, GUI, OBS, or simulation mode.

Usage:
    python tools/test_cambot.py --cam cambot1
    python tools/test_cambot.py --cam cambot2 --port COM4 --camera-index 2

Controls:
    y        toggle detector: YOLO (learned shape, no colour tuning needed)
             vs HSV (colour + roundness, the calibration window below)
    t        toggle auto-track (visual servo centres the ball closed-loop)
    p        run a servo sweep test (pan then tilt, full range) to confirm
             channel mapping and direction without needing a ball
    b        apply the white-ball HSV preset (H 20-120, S 0-70, V 255-255)
    c        centre servos (pan=0, tilt=0) and stop auto-track
    w/s      manual tilt up/down    (when auto-track is off)
    a/d      manual pan left/right  (when auto-track is off)
    q / ESC  quit (prints the calibrated HSV range to copy into config.json)

YOLO needs `pip install ultralytics`; if that's not installed, pressing 'y'
prints an error and stays on HSV. If the ball won't detect at all in HSV
mode, drag "Min Round x100" down to 0 first to check whether the colour mask
(top-right thumbnail) is picking up anything at all before tuning shape -- a
persistently empty mask means S hi/V lo still need adjusting for your
lighting, not the roundness filter.
"""

import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import ConfigManager
from modules.esp32_link import ESP32Link
from modules.ball_detect import find_ball_hsv, YoloBallDetector

TRIM_GAIN = 3.0    # deg of target offset per unit of normalised image offset
TRIM_MAX = 3.0     # deg, clamp per frame so one bad detection can't skew far
TRIM_DEADBAND = 0.06   # ignore small offsets -- avoids dithering on detection noise
JOG_STEP = 3.0      # deg per manual key press
SWEEP_STEP_DEG = 5
SWEEP_DWELL_S = 0.03
TILT_HOME_DEG = 90.0   # tilt centre (1500us): CamBots are mounted so this
                       # points the camera straight down at the field


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def accel_step(pos, vel, target, dt, gain, max_speed, max_accel):
    """Same speed/acceleration-limited motion profile as
    core/ptz_tracker.py's _accel_step -- ramps toward `target` instead of
    jumping there, which is what actually kills oscillation/hunting."""
    desired_vel = clamp((target - pos) * gain, -max_speed, max_speed)
    max_dv = max_accel * dt
    vel = clamp(desired_vel, vel - max_dv, vel + max_dv)
    return pos + vel * dt, vel


class CamBotTester:
    """Holds one CamBot's config + live commanded pan/tilt state, same
    convention as core/ptz_tracker.py: pan is signed degrees from dead-centre
    (0 deg = 1500us), tilt is degrees in a 0-180 sweep where dead-centre
    (1500us) is 90 deg (camera pointing straight down)."""

    def __init__(self, config, cam_key, camera_index_override=None):
        cam_cfg = config.get(f"cameras.{cam_key}")
        if cam_cfg is None:
            raise SystemExit(f"No camera '{cam_key}' in config. Available: "
                             f"{list(config.get('cameras', {}).keys())}")
        if cam_cfg.get("type") != "ptz":
            raise SystemExit(f"Camera '{cam_key}' is not a pan-tilt camera "
                             f"(type={cam_cfg.get('type')}).")

        self.capture_index = (camera_index_override if camera_index_override is not None
                              else cam_cfg.get("capture_index", 0))
        self.pan_channel = cam_cfg.get("pan_channel", 0)
        self.tilt_channel = cam_cfg.get("tilt_channel", 1)
        self.pan_center_us = cam_cfg.get("pan_center_us", 1500)
        self.tilt_center_us = cam_cfg.get("tilt_center_us", 1500)
        self.pan_us_per_deg = cam_cfg.get("pan_us_per_deg", -5.56)
        self.tilt_us_per_deg = cam_cfg.get("tilt_us_per_deg", 5.56)
        self.pan_lo, self.pan_hi = cam_cfg.get("pan_range", [-90, 90])
        self.tilt_lo, self.tilt_hi = cam_cfg.get("tilt_range", [0, 180])

        self.gain = config.get("ptz.tracking_gain", 30.0)
        self.max_speed = config.get("ptz.max_speed_dps", 2400.0)
        self.max_accel = config.get("ptz.max_accel_dps2", 12000.0)

        self.pan_deg = 0.0
        self.tilt_deg = TILT_HOME_DEG
        self.pan_vel = 0.0
        self.tilt_vel = 0.0
        self.auto_track = False

    def step_toward(self, pan_target, tilt_target, dt):
        """Ramp pan_deg/tilt_deg toward the targets under the speed/accel
        limit (used by auto-track), instead of jumping straight there."""
        self.pan_deg, self.pan_vel = accel_step(self.pan_deg, self.pan_vel, pan_target, dt,
                                                self.gain, self.max_speed, self.max_accel)
        self.tilt_deg, self.tilt_vel = accel_step(self.tilt_deg, self.tilt_vel, tilt_target, dt,
                                                  self.gain, self.max_speed, self.max_accel)
        self.pan_deg = clamp(self.pan_deg, self.pan_lo, self.pan_hi)
        self.tilt_deg = clamp(self.tilt_deg, self.tilt_lo, self.tilt_hi)

    def pulses_us(self):
        pan_us = clamp(self.pan_center_us + self.pan_deg * self.pan_us_per_deg, 500, 2500)
        tilt_us = clamp(self.tilt_center_us
                        + (self.tilt_deg - TILT_HOME_DEG) * self.tilt_us_per_deg, 500, 2500)
        return int(round(pan_us)), int(round(tilt_us))

    def push(self, link):
        pan_us, tilt_us = self.pulses_us()
        link.set_servos({self.pan_channel: pan_us, self.tilt_channel: tilt_us})
        return pan_us, tilt_us


def detect_ball_hsv(frame, lower, upper, min_area=20, min_circularity=0.65):
    """Same colour + roundness detector as modules/ball_detect.py (used by
    the production system), but also returns circularity for the overlay and
    the mask for calibration -- a similarly-coloured non-round object (e.g.
    a robot) won't pass the roundness check."""
    result, mask = find_ball_hsv(frame, lower, upper, min_area, min_circularity)
    if result is None:
        return None, mask
    px, py, _radius, circularity = result
    h, w = frame.shape[:2]
    dx = (px / w - 0.5) * 2.0
    dy = (py / h - 0.5) * 2.0
    return (px, py, dx, dy, circularity), mask


def detect_ball_yolo(frame, detector):
    """Wraps YoloBallDetector.detect() to match detect_ball_hsv()'s return
    shape: ((px, py, dx, dy, confidence), mask). mask is always None -- YOLO
    has no threshold mask to show."""
    result = detector.detect(frame)
    if result is None:
        return None, None
    px, py, _radius, conf = result
    h, w = frame.shape[:2]
    dx = (px / w - 0.5) * 2.0
    dy = (py / h - 0.5) * 2.0
    return (px, py, dx, dy, conf), None


def make_trackbars(window, lower, upper, min_circularity):
    def _noop(_v):
        pass
    cv2.namedWindow(window)
    cv2.createTrackbar("H lo", window, lower[0], 179, _noop)
    cv2.createTrackbar("S lo", window, lower[1], 255, _noop)
    cv2.createTrackbar("V lo", window, lower[2], 255, _noop)
    cv2.createTrackbar("H hi", window, upper[0], 179, _noop)
    cv2.createTrackbar("S hi", window, upper[1], 255, _noop)
    cv2.createTrackbar("V hi", window, upper[2], 255, _noop)
    # Roundness filter (x100) -- rejects similarly-coloured non-round blobs
    # like a robot body; raise it if the ball detector still picks up junk,
    # lower it if a legitimately round ball is being rejected.
    cv2.createTrackbar("Min Round x100", window, int(round(min_circularity * 100)), 100, _noop)


def read_trackbars(window):
    lower = [cv2.getTrackbarPos("H lo", window), cv2.getTrackbarPos("S lo", window),
             cv2.getTrackbarPos("V lo", window)]
    upper = [cv2.getTrackbarPos("H hi", window), cv2.getTrackbarPos("S hi", window),
             cv2.getTrackbarPos("V hi", window)]
    min_circularity = cv2.getTrackbarPos("Min Round x100", window) / 100.0
    return lower, upper, min_circularity


def draw_overlay(frame, cam_key, tester, link, fps, detected, dx, dy, pan_us, tilt_us,
                 score=None, mode="hsv"):
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
    if detected:
        px = int(w / 2 + dx * w / 2)
        py = int(h / 2 + dy * h / 2)
        cv2.drawMarker(frame, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.line(frame, (cx, cy), (px, py), (0, 200, 255), 1)

    hw_txt = "SIM (no serial)" if link.simulate else "LIVE"
    score_label = "conf" if mode == "yolo" else "round"
    lines = [
        f"{cam_key}  cam#{tester.capture_index}  servo:{hw_txt}  {fps:.0f}fps  "
        f"detector:{mode.upper()} (y=toggle)",
        f"AUTO-TRACK: {'ON' if tester.auto_track else 'OFF'}   "
        f"(t=toggle  p=sweep  c=centre  wasd=jog  q=quit)",
        f"pan {tester.pan_deg:+.1f} deg / {pan_us}us   "
        f"tilt {tester.tilt_deg:.1f} deg / {tilt_us}us",
        f"ball: {'dx=%.2f dy=%.2f %s=%.2f' % (dx, dy, score_label, score or 0.0) if detected else 'NOT DETECTED'}",
    ]
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (8, 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   (255, 255, 255), 1, cv2.LINE_AA)


def sweep_axis(cap, link, tester, win, hsv_win, axis):
    lo, hi = (tester.pan_lo, tester.pan_hi) if axis == "pan" else (tester.tilt_lo, tester.tilt_hi)
    print(f"[CamBotTest] Sweeping {axis.upper()} from {lo} to {hi} deg...")
    path = list(range(int(lo), int(hi) + 1, SWEEP_STEP_DEG)) + \
        list(range(int(hi), int(lo) - 1, -SWEEP_STEP_DEG))
    for deg in path:
        if axis == "pan":
            tester.pan_deg = deg
        else:
            tester.tilt_deg = deg
        pan_us, tilt_us = tester.push(link)
        ok, frame = cap.read()
        if ok:
            lower, upper, min_circ = read_trackbars(hsv_win)
            result, _ = detect_ball_hsv(frame, lower, upper, min_circularity=min_circ)
            detected = result is not None
            dx, dy, circularity = (result[2], result[3], result[4]) if detected else (0.0, 0.0, 0.0)
            draw_overlay(frame, f"SWEEPING {axis.upper()}", tester, link, 0.0,
                        detected, dx, dy, pan_us, tilt_us, circularity)
            cv2.imshow(win, frame)
            cv2.waitKey(1)
        time.sleep(SWEEP_DWELL_S)
    if axis == "pan":
        tester.pan_deg = 0.0
    else:
        tester.tilt_deg = TILT_HOME_DEG
    tester.push(link)
    print(f"[CamBotTest] {axis.upper()} sweep done, centred.")


def pick_camera_dialog(config, default_cam):
    """Small pre-flight picker: choose which CamBot to test from a dropdown,
    with optional serial-port / camera-index overrides.

    Returns {"cam", "port", "camera_index"} or None if the user cancelled.
    """
    import customtkinter as ctk

    ptz_keys = [k for k, c in config.get("cameras", {}).items() if c.get("type") == "ptz"]
    if not ptz_keys:
        raise SystemExit("No pan-tilt ('ptz') cameras found in config.")

    result = {}

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    root.title("CamBot Test")
    root.geometry("360x260")
    root.resizable(False, False)

    ctk.CTkLabel(root, text="CamBot Bring-Up Test",
                font=("Arial", 16, "bold")).pack(pady=(18, 12))

    def field(label, widget_factory):
        row = ctk.CTkFrame(root, fg_color="transparent")
        row.pack(fill="x", padx=24, pady=6)
        ctk.CTkLabel(row, text=label, width=95, anchor="w").pack(side="left")
        widget = widget_factory(row)
        widget.pack(side="left", fill="x", expand=True)
        return widget

    cam_combo = field("Camera", lambda p: ctk.CTkComboBox(p, values=ptz_keys, width=180))
    cam_combo.set(default_cam if default_cam in ptz_keys else ptz_keys[0])

    port_entry = field("Serial port", lambda p: ctk.CTkEntry(p, width=180))
    port_entry.insert(0, config.get("esp32.serial_port", "COM3"))

    idx_entry = field("Camera index", lambda p: ctk.CTkEntry(
        p, width=180, placeholder_text="default: cameras.<cam>.capture_index"))

    def on_start(_event=None):
        result["cam"] = cam_combo.get()
        result["port"] = port_entry.get().strip() or None
        idx_raw = idx_entry.get().strip()
        result["camera_index"] = int(idx_raw) if idx_raw.lstrip("-").isdigit() else None
        root.destroy()

    def on_cancel():
        root.destroy()

    btns = ctk.CTkFrame(root, fg_color="transparent")
    btns.pack(pady=20)
    ctk.CTkButton(btns, text="Start Test", command=on_start).pack(side="left", padx=6)
    ctk.CTkButton(btns, text="Cancel", fg_color="#616161", command=on_cancel).pack(side="left", padx=6)

    root.bind("<Return>", on_start)
    root.protocol("WM_DELETE_WINDOW", on_cancel)
    root.update_idletasks()
    w, h = 360, 260
    x = (root.winfo_screenwidth() - w) // 2
    y = (root.winfo_screenheight() - h) // 2
    root.geometry(f"{w}x{h}+{x}+{y}")
    root.mainloop()

    return result if "cam" in result else None


def main():
    parser = argparse.ArgumentParser(
        description="CamBot ball-tracking + servo bring-up test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument("--cam", default=None,
                        help="camera key from config.json; skips the picker dialog "
                             "when given (default: show a dropdown to pick)")
    parser.add_argument("--config", default="config.json", help="path to config.json")
    parser.add_argument("--port", default=None, help="override esp32.serial_port")
    parser.add_argument("--camera-index", type=int, default=None,
                        help="override cameras.<cam>.capture_index")
    args = parser.parse_args()

    config = ConfigManager(args.config)

    cam_key, port, camera_index = args.cam, args.port, args.camera_index
    if cam_key is None:
        picked = pick_camera_dialog(config, "cambot1")
        if picked is None:
            print("[CamBotTest] Cancelled.")
            return
        cam_key = picked["cam"]
        port = port or picked["port"]
        camera_index = camera_index if camera_index is not None else picked["camera_index"]

    if port:
        config.set("esp32.serial_port", port)

    tester = CamBotTester(config, cam_key, camera_index)
    ball_cfg = config.get("vision.ball", {})
    hsv_lower = list(ball_cfg.get("hsv_lower", [0, 0, 170]))
    hsv_upper = list(ball_cfg.get("hsv_upper", [179, 70, 255]))
    min_area = ball_cfg.get("min_area_px", 20)
    min_circularity = ball_cfg.get("min_circularity", 0.65)

    mode = ball_cfg.get("detector", "yolo")
    if mode not in ("yolo", "hsv"):
        mode = "hsv"
    yolo_detector = YoloBallDetector(
        ball_cfg.get("yolo_model", "yolo11m.pt"),
        ball_cfg.get("yolo_confidence", 0.30),
        ball_cfg.get("yolo_imgsz", 640),
        ball_cfg.get("yolo_device", "auto"),
        ball_cfg.get("yolo_half", True),
    )   # model loads lazily on first .detect() -- doesn't block startup

    print(f"[CamBotTest] Testing '{cam_key}': camera index {tester.capture_index}, "
         f"servo channels pan={tester.pan_channel} tilt={tester.tilt_channel}")

    cap = cv2.VideoCapture(tester.capture_index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera index {tester.capture_index}. "
                         f"Check --camera-index or cameras.{cam_key}.capture_index.")

    link = ESP32Link(config)
    link.simulate = False   # force a real attempt: this tool is for hardware bring-up
    link.connect()
    if link.simulate:
        print("[CamBotTest] WARNING: ESP32 not connected -- servo commands will NOT "
             "reach hardware. Check --port / esp32.serial_port and the USB connection.")
    else:
        print(f"[CamBotTest] ESP32 connected on {link.port}.")

    win = "CamBot Test"
    hsv_win = "HSV Calibration"
    cv2.namedWindow(win)
    make_trackbars(hsv_win, hsv_lower, hsv_upper, min_circularity)
    print(__doc__)
    print(f"[CamBotTest] Starting detector: {mode.upper()} "
         f"(config: vision.ball.detector). Press 'y' to toggle.")

    tester.push(link)   # centre on start
    last_t = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[CamBotTest] frame grab failed")
                break

            now = time.monotonic()
            dt = clamp(now - last_t, 0.0, 0.1)
            last_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            lower, upper, min_circ = read_trackbars(hsv_win)
            if mode == "yolo":
                result, mask = detect_ball_yolo(frame, yolo_detector)
            else:
                result, mask = detect_ball_hsv(frame, lower, upper, min_area, min_circ)
            detected = result is not None
            dx = dy = score = 0.0
            if detected:
                _, _, dx, dy, score = result
                if tester.auto_track:
                    tdx = 0.0 if abs(dx) < TRIM_DEADBAND else dx
                    tdy = 0.0 if abs(dy) < TRIM_DEADBAND else dy
                    trim_pan = clamp(tdx * TRIM_GAIN, -TRIM_MAX, TRIM_MAX)
                    trim_tilt = clamp(tdy * TRIM_GAIN, -TRIM_MAX, TRIM_MAX)
                    tester.step_toward(tester.pan_deg + trim_pan, tester.tilt_deg + trim_tilt, dt)

            pan_us, tilt_us = tester.push(link)

            draw_overlay(frame, cam_key, tester, link, fps, detected, dx, dy, pan_us, tilt_us,
                        score, mode)
            h, w = frame.shape[:2]
            if mask is not None:
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                mask_small = cv2.resize(mask_bgr, (w // 4, h // 4))
                mh, mw = mask_small.shape[:2]
                frame[8:8 + mh, w - 8 - mw:w - 8] = mask_small

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('t'):
                tester.auto_track = not tester.auto_track
                print(f"[CamBotTest] auto-track {'ON' if tester.auto_track else 'OFF'}")
            elif key == ord('y'):
                if mode == "hsv":
                    if yolo_detector.available:
                        mode = "yolo"
                        print("[CamBotTest] Switched to YOLO detection.")
                    else:
                        print("[CamBotTest] YOLO unavailable (see load error above) -- "
                             "staying on HSV. `pip install ultralytics` to enable it.")
                else:
                    mode = "hsv"
                    print("[CamBotTest] Switched to HSV detection.")
            elif key == ord('b'):
                cv2.setTrackbarPos("H lo", hsv_win, 20)
                cv2.setTrackbarPos("S lo", hsv_win, 0)
                cv2.setTrackbarPos("V lo", hsv_win, 255)
                cv2.setTrackbarPos("H hi", hsv_win, 120)
                cv2.setTrackbarPos("S hi", hsv_win, 70)
                cv2.setTrackbarPos("V hi", hsv_win, 255)
                print("[CamBotTest] Applied white-ball preset (hue full range, "
                     "low saturation, high value) -- fine-tune S hi / V lo from here.")
            elif key == ord('c'):
                tester.auto_track = False
                tester.pan_deg = 0.0
                tester.tilt_deg = TILT_HOME_DEG
                tester.pan_vel = tester.tilt_vel = 0.0
            elif key == ord('p'):
                tester.auto_track = False
                tester.pan_vel = tester.tilt_vel = 0.0
                sweep_axis(cap, link, tester, win, hsv_win, "pan")
                sweep_axis(cap, link, tester, win, hsv_win, "tilt")
            elif not tester.auto_track:
                if key == ord('a'):
                    tester.pan_deg = clamp(tester.pan_deg - JOG_STEP, tester.pan_lo, tester.pan_hi)
                    tester.pan_vel = 0.0
                elif key == ord('d'):
                    tester.pan_deg = clamp(tester.pan_deg + JOG_STEP, tester.pan_lo, tester.pan_hi)
                    tester.pan_vel = 0.0
                elif key == ord('w'):
                    tester.tilt_deg = clamp(tester.tilt_deg - JOG_STEP, tester.tilt_lo, tester.tilt_hi)
                    tester.tilt_vel = 0.0
                elif key == ord('s'):
                    tester.tilt_deg = clamp(tester.tilt_deg + JOG_STEP, tester.tilt_lo, tester.tilt_hi)
                    tester.tilt_vel = 0.0
    finally:
        try:
            final_lower, final_upper, final_circ = read_trackbars(hsv_win)
        except cv2.error:
            final_lower, final_upper, final_circ = hsv_lower, hsv_upper, min_circularity
        cap.release()
        link.disconnect()
        cv2.destroyAllWindows()
        print("\n[CamBotTest] Final settings (copy into config.json vision.ball if it "
             "tracked well):")
        print(f'    "hsv_lower": {final_lower}, "hsv_upper": {final_upper}, '
             f'"min_circularity": {final_circ}')


if __name__ == "__main__":
    main()
