"""CamBot bring-up test, integrated into the main GUI as a tab.

Same feature set as tools/test_cambot.py (which remains usable standalone):
detector toggle (YOLO/HSV), auto-track, servo sweep, white-ball HSV preset,
centre, WASD jog, live HSV calibration sliders with mask thumbnail -- plus a
bounding box drawn around the detected ball.

Instead of opening its own camera + serial port, it borrows the engine's:
frames and detections come from the engine's CamBotVision (which already owns
the capture device), and servo pulses go out over the engine's ESP32Link.
While "Take Control" is engaged, CameraTracker.manual_override hands that
rig's servos to this tab so the autonomous tracker and the test controller
never fight over one channel. The engine must be running (it owns the
camera + serial connections).

Keys (handled app-wide while this tab is selected and control is engaged):
    y  toggle detector    t  toggle auto-track   p  servo sweep
    b  white-ball preset  c  centre servos       w/a/s/d  jog tilt/pan
"""

import time
import threading

import tkinter as tk
import customtkinter as ctk

import cv2
from PIL import Image, ImageTk

from core.ptz_tracker import _accel_step, _clamp

TRIM_GAIN = 3.0    # deg of target offset per unit of normalised image offset
TRIM_MAX = 3.0     # deg, clamp per frame so one bad detection can't skew far
TRIM_DEADBAND = 0.06   # ignore small offsets -- avoids dithering on detection noise
TRIM_FRESH_S = 0.3     # ignore stale detections
JOG_STEP = 3.0      # deg per manual key press
SWEEP_STEP_DEG = 5
SWEEP_DWELL_S = 0.03
TILT_HOME_DEG = 90.0   # tilt centre (1500us): CamBots are mounted so this
                       # points the camera straight down at the field

WHITE_BALL_PRESET = ([20, 0, 255], [120, 70, 255])


class CamBotTestController:
    """Owns one CamBot's commanded pan/tilt while the test tab has control.

    Runs its own ~60Hz thread (started by engage, stopped by release) so
    auto-track and sweeps aren't tied to the GUI's slower poll rate. Same
    angle conventions as core/ptz_tracker.py: pan is signed degrees from
    dead-centre (0 deg = 1500us), tilt is 0-180 deg where 90 (1500us) points
    the camera straight down.
    """

    TICK_S = 1.0 / 60.0

    def __init__(self, config, engine):
        self.config = config
        self.engine = engine
        self.cam_key = None

        self.pan_deg = 0.0
        self.tilt_deg = TILT_HOME_DEG
        self.pan_vel = 0.0
        self.tilt_vel = 0.0
        self.auto_track = False

        self._thread = None
        self._running = False
        self._sweep = None   # (steps list, index, next_time) or None

        self._load_cam(config.get("cameras", {}) and
                       next(iter(k for k, c in config.get("cameras", {}).items()
                                 if c.get("type") == "ptz"), None))

    # ------------------------------------------------------------- lifecycle
    def _load_cam(self, cam_key):
        if cam_key is None:
            return
        cfg = self.config.get(f"cameras.{cam_key}", {})
        self.cam_key = cam_key
        self.pan_channel = cfg.get("pan_channel", 0)
        self.tilt_channel = cfg.get("tilt_channel", 1)
        self.pan_center_us = cfg.get("pan_center_us", 1500)
        self.tilt_center_us = cfg.get("tilt_center_us", 1500)
        self.pan_us_per_deg = cfg.get("pan_us_per_deg", -5.56)
        self.tilt_us_per_deg = cfg.get("tilt_us_per_deg", 5.56)
        self.pan_lo, self.pan_hi = cfg.get("pan_range", [-90, 90])
        self.tilt_lo, self.tilt_hi = cfg.get("tilt_range", [0, 180])
        self.gain = self.config.get("ptz.tracking_gain", 30.0)
        self.max_speed = self.config.get("ptz.max_speed_dps", 2400.0)
        self.max_accel = self.config.get("ptz.max_accel_dps2", 12000.0)

    @property
    def engaged(self):
        return self._running

    def engage(self, cam_key):
        """Take this rig's servos from the autonomous tracker."""
        if self._running:
            self.release()
        self._load_cam(cam_key)
        self.pan_deg, self.tilt_deg = 0.0, TILT_HOME_DEG
        self.pan_vel = self.tilt_vel = 0.0
        self.auto_track = False
        self._sweep = None
        self.engine.tracker.set_manual(cam_key, True)
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def release(self):
        """Hand the servos back to the autonomous tracker."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cam_key:
            self.engine.tracker.sync_manual_state(self.cam_key,
                                                  self.pan_deg, self.tilt_deg)
            self.engine.tracker.set_manual(self.cam_key, False)

    # ------------------------------------------------------------- commands
    def jog(self, d_pan, d_tilt):
        if self.auto_track or self._sweep:
            return
        self.pan_deg = _clamp(self.pan_deg + d_pan, self.pan_lo, self.pan_hi)
        self.tilt_deg = _clamp(self.tilt_deg + d_tilt, self.tilt_lo, self.tilt_hi)
        self.pan_vel = self.tilt_vel = 0.0

    def centre(self):
        self.auto_track = False
        self._sweep = None
        self.pan_deg, self.tilt_deg = 0.0, TILT_HOME_DEG
        self.pan_vel = self.tilt_vel = 0.0

    def toggle_auto_track(self):
        self.auto_track = not self.auto_track
        return self.auto_track

    def start_sweep(self):
        """Pan lo->hi->lo, then tilt, same as the standalone tool's 'p'."""
        self.auto_track = False
        self.pan_vel = self.tilt_vel = 0.0
        steps = []
        for axis, lo, hi in (("pan", self.pan_lo, self.pan_hi),
                             ("tilt", self.tilt_lo, self.tilt_hi)):
            path = list(range(int(lo), int(hi) + 1, SWEEP_STEP_DEG)) + \
                list(range(int(hi), int(lo) - 1, -SWEEP_STEP_DEG))
            steps += [(axis, deg) for deg in path]
            steps.append((axis, 0.0 if axis == "pan" else TILT_HOME_DEG))
        self._sweep = {"steps": steps, "i": 0, "next": time.monotonic()}

    @property
    def sweeping(self):
        return self._sweep is not None

    # ----------------------------------------------------------------- loop
    def _loop(self):
        last_t = time.monotonic()
        while self._running:
            now = time.monotonic()
            dt = _clamp(now - last_t, 0.0, 0.1)
            last_t = now

            sweep = self._sweep
            if sweep is not None:
                if now >= sweep["next"]:
                    axis, deg = sweep["steps"][sweep["i"]]
                    if axis == "pan":
                        self.pan_deg = _clamp(deg, self.pan_lo, self.pan_hi)
                    else:
                        self.tilt_deg = _clamp(deg, self.tilt_lo, self.tilt_hi)
                    sweep["i"] += 1
                    sweep["next"] = now + SWEEP_DWELL_S
                    if sweep["i"] >= len(sweep["steps"]):
                        self._sweep = None
            elif self.auto_track:
                cbv = self.engine.cambot_vision.get(self.cam_key)
                det = cbv.get_detection() if cbv else {"detected": False}
                if det.get("detected") and now - det.get("t", 0) <= TRIM_FRESH_S:
                    dx = 0.0 if abs(det["dx"]) < TRIM_DEADBAND else det["dx"]
                    dy = 0.0 if abs(det["dy"]) < TRIM_DEADBAND else det["dy"]
                    t_pan = self.pan_deg + _clamp(dx * TRIM_GAIN, -TRIM_MAX, TRIM_MAX)
                    t_tilt = self.tilt_deg + _clamp(dy * TRIM_GAIN, -TRIM_MAX, TRIM_MAX)
                    self.pan_deg, self.pan_vel = _accel_step(
                        self.pan_deg, self.pan_vel, t_pan, dt,
                        self.gain, self.max_speed, self.max_accel)
                    self.tilt_deg, self.tilt_vel = _accel_step(
                        self.tilt_deg, self.tilt_vel, t_tilt, dt,
                        self.gain, self.max_speed, self.max_accel)
                    self.pan_deg = _clamp(self.pan_deg, self.pan_lo, self.pan_hi)
                    self.tilt_deg = _clamp(self.tilt_deg, self.tilt_lo, self.tilt_hi)

            self.push()
            time.sleep(self.TICK_S)

    def pulses_us(self):
        pan_us = _clamp(self.pan_center_us + self.pan_deg * self.pan_us_per_deg,
                        500, 2500)
        tilt_us = _clamp(self.tilt_center_us
                         + (self.tilt_deg - TILT_HOME_DEG) * self.tilt_us_per_deg,
                         500, 2500)
        return int(round(pan_us)), int(round(tilt_us))

    def push(self):
        pan_us, tilt_us = self.pulses_us()
        self.engine.link.set_servos({self.pan_channel: pan_us,
                                     self.tilt_channel: tilt_us})
        return pan_us, tilt_us


class CamBotTestPanel(ctk.CTkFrame):
    """The "CamBot Test" tab: live view + controls + HSV calibration."""

    VIEW_W, VIEW_H = 620, 400

    def __init__(self, parent, config, engine):
        super().__init__(parent, fg_color="transparent")
        self.config = config
        self.engine = engine
        self.controller = CamBotTestController(config, engine)
        self._photo = None
        self._fps = 0.0
        self._last_frame_t = None
        self._status_hold_until = 0.0   # keep warnings visible past the poll loop

        self.pack(fill="both", expand=True)
        self._build()

    # -------------------------------------------------------------- layout
    def _build(self):
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=4)

        # Top row: camera picker + take control.
        row = ctk.CTkFrame(left, fg_color="transparent")
        row.pack(fill="x", pady=(0, 6))
        ptz_keys = [k for k, c in self.config.get("cameras", {}).items()
                    if c.get("type") == "ptz"]
        ctk.CTkLabel(row, text="CamBot").pack(side="left", padx=(0, 6))
        self.cam_combo = ctk.CTkComboBox(row, values=ptz_keys, width=130,
                                         command=self._on_cam_changed)
        if ptz_keys:
            self.cam_combo.set(ptz_keys[0])
        self.cam_combo.pack(side="left", padx=(0, 10))
        self.btn_control = ctk.CTkButton(row, text="🎮  Take Control", width=150,
                                         command=self._toggle_control)
        self.btn_control.pack(side="left", padx=(0, 10))
        self.lbl_status = ctk.CTkLabel(row, text="engine stopped?", text_color="gray")
        self.lbl_status.pack(side="left")

        self.view = tk.Label(left, bg="#101216", width=self.VIEW_W, height=self.VIEW_H)
        self.view.pack()

        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.pack(pady=8)
        self.btn_detector = ctk.CTkButton(btns, text="Detector: -", width=130,
                                          command=self._toggle_detector)
        self.btn_detector.pack(side="left", padx=4)
        self.btn_track = ctk.CTkButton(btns, text="Auto-Track: OFF", width=140,
                                       fg_color="#616161", command=self._toggle_track)
        self.btn_track.pack(side="left", padx=4)
        ctk.CTkButton(btns, text="Sweep (p)", width=90, fg_color="#616161",
                      command=self._sweep).pack(side="left", padx=4)
        ctk.CTkButton(btns, text="Centre (c)", width=90, fg_color="#616161",
                      command=self._centre).pack(side="left", padx=4)

        jog = ctk.CTkFrame(left, fg_color="transparent")
        jog.pack()
        ctk.CTkLabel(jog, text="Jog:  w/s tilt   a/d pan   (keys work while this "
                     "tab is open and control is taken)",
                     text_color="gray").pack()

        # Right column: HSV calibration.
        right = ctk.CTkFrame(self, width=270)
        right.pack(side="right", fill="y", padx=(0, 4), pady=4)
        right.pack_propagate(False)
        ctk.CTkLabel(right, text="HSV Calibration",
                     font=("Arial", 14, "bold")).pack(pady=(10, 2))
        ctk.CTkLabel(right, text="Used by the HSV detector only. Mask thumbnail "
                     "shows top-right in the view.", text_color="gray",
                     wraplength=240, justify="left").pack(pady=(0, 6), padx=10)

        ball_cfg = self.config.get("vision.ball", {})
        lower = list(ball_cfg.get("hsv_lower", [0, 0, 170]))
        upper = list(ball_cfg.get("hsv_upper", [179, 70, 255]))
        min_circ = ball_cfg.get("min_circularity", 0.65)

        self._sliders = {}
        for name, maxv, init in (("H lo", 179, lower[0]), ("S lo", 255, lower[1]),
                                 ("V lo", 255, lower[2]), ("H hi", 179, upper[0]),
                                 ("S hi", 255, upper[1]), ("V hi", 255, upper[2]),
                                 ("Min Round x100", 100, int(round(min_circ * 100)))):
            frame = ctk.CTkFrame(right, fg_color="transparent")
            frame.pack(fill="x", padx=10, pady=2)
            lbl = ctk.CTkLabel(frame, text=f"{name}: {init}", width=120, anchor="w")
            lbl.pack(side="left")
            slider = ctk.CTkSlider(frame, from_=0, to=maxv, number_of_steps=maxv,
                                   width=120,
                                   command=lambda v, n=name: self._on_slider(n, v))
            slider.set(init)
            slider.pack(side="left")
            self._sliders[name] = (slider, lbl)

        ctk.CTkButton(right, text="⚪  White-Ball Preset (b)",
                      command=self._preset_white).pack(pady=(12, 4), padx=10, fill="x")
        ctk.CTkButton(right, text="💾  Save HSV to Config", fg_color="#00695c",
                      command=self._save_hsv).pack(pady=4, padx=10, fill="x")
        self.lbl_hsv_status = ctk.CTkLabel(right, text="", text_color="#66bb6a")
        self.lbl_hsv_status.pack(pady=4)

    # ------------------------------------------------------------- helpers
    def _cbv(self):
        return self.engine.cambot_vision.get(self.controller.cam_key
                                             if self.controller.engaged
                                             else self.cam_combo.get())

    def _slider_values(self):
        get = lambda n: int(round(self._sliders[n][0].get()))
        lower = [get("H lo"), get("S lo"), get("V lo")]
        upper = [get("H hi"), get("S hi"), get("V hi")]
        return lower, upper, get("Min Round x100") / 100.0

    # ------------------------------------------------------------- actions
    def _toggle_control(self):
        if self.controller.engaged:
            self.controller.release()
            self.btn_control.configure(text="🎮  Take Control", fg_color=["#3B8ED0", "#1F6AA5"])
        else:
            if not self.engine.world.running:
                self.lbl_status.configure(text="Start the engine first", text_color="#e53935")
                self._status_hold_until = time.monotonic() + 3.0
                return
            self.controller.engage(self.cam_combo.get())
            self.controller.push()   # centre on start
            self.btn_control.configure(text="✋  Release Control", fg_color="#8e2b2b")

    def _on_cam_changed(self, _value):
        if self.controller.engaged:
            self.controller.release()
            self.btn_control.configure(text="🎮  Take Control", fg_color=["#3B8ED0", "#1F6AA5"])

    DETECTOR_CYCLE = ["hybrid", "yolo", "hsv"]

    def _toggle_detector(self):
        cbv = self._cbv()
        if cbv is None:
            return
        current = cbv.get_detector_mode()
        i = (self.DETECTOR_CYCLE.index(current) + 1) % len(self.DETECTOR_CYCLE) \
            if current in self.DETECTOR_CYCLE else 0
        cbv.set_detector_mode(self.DETECTOR_CYCLE[i])

    def _toggle_track(self):
        if not self.controller.engaged:
            self.lbl_status.configure(
                text="Take Control first -- auto-track needs the servos",
                text_color="#fbc02d")
            self._status_hold_until = time.monotonic() + 3.0
            return
        on = self.controller.toggle_auto_track()
        self.btn_track.configure(text=f"Auto-Track: {'ON' if on else 'OFF'}",
                                 fg_color="#2e7d32" if on else "#616161")

    def _sweep(self):
        if self.controller.engaged:
            self.controller.start_sweep()

    def _centre(self):
        if self.controller.engaged:
            self.controller.centre()
            self.btn_track.configure(text="Auto-Track: OFF", fg_color="#616161")

    def _preset_white(self):
        lower, upper = WHITE_BALL_PRESET
        for name, val in zip(("H lo", "S lo", "V lo"), lower):
            self._sliders[name][0].set(val)
            self._sliders[name][1].configure(text=f"{name}: {val}")
        for name, val in zip(("H hi", "S hi", "V hi"), upper):
            self._sliders[name][0].set(val)
            self._sliders[name][1].configure(text=f"{name}: {val}")
        self._push_hsv()

    def _on_slider(self, name, value):
        self._sliders[name][1].configure(text=f"{name}: {int(round(value))}")
        self._push_hsv()

    def _push_hsv(self):
        cbv = self._cbv()
        if cbv is not None:
            lower, upper, min_circ = self._slider_values()
            cbv.set_hsv_params(lower, upper, min_circularity=min_circ)

    def _save_hsv(self):
        lower, upper, min_circ = self._slider_values()
        self.config.set("vision.ball.hsv_lower", lower)
        self.config.set("vision.ball.hsv_upper", upper)
        self.config.set("vision.ball.min_circularity", min_circ)
        self.config.save_config()
        self.lbl_hsv_status.configure(text="Saved ✓")
        self.after(2500, lambda: self.lbl_hsv_status.configure(text=""))

    # ------------------------------------------------------------ keyboard
    def handle_key(self, char):
        """App-level key routing while this tab is selected."""
        if char == "y":
            self._toggle_detector()
        elif not self.controller.engaged:
            return
        elif char == "t":
            self._toggle_track()
        elif char == "p":
            self._sweep()
        elif char == "c":
            self._centre()
        elif char == "b":
            self._preset_white()
        elif char == "a":
            self.controller.jog(-JOG_STEP, 0)
        elif char == "d":
            self.controller.jog(JOG_STEP, 0)
        elif char == "w":
            self.controller.jog(0, -JOG_STEP)
        elif char == "s":
            self.controller.jog(0, JOG_STEP)

    # ------------------------------------------------------------ rendering
    def update_view(self):
        """Called from the app's poll loop while this tab is selected."""
        cam_key = (self.controller.cam_key if self.controller.engaged
                   else self.cam_combo.get())
        cbv = self.engine.cambot_vision.get(cam_key)
        frame = cbv.get_frame() if cbv is not None else None

        import numpy as np
        w, h = self.VIEW_W, self.VIEW_H
        if frame is None:
            img = np.full((h, w, 3), (24, 26, 30), dtype=np.uint8)
            msg = ("NO SIGNAL -- start the engine (real mode) to open the "
                   "CamBot cameras" if not self.engine.world.running
                   else "NO SIGNAL")
            cv2.putText(img, msg, (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (80, 80, 200), 1, cv2.LINE_AA)
            mode = "-"
        else:
            fh, fw = frame.shape[:2]
            img = cv2.resize(frame, (w, h))
            det = cbv.get_detection()
            mode = det.get("mode", "-")

            now = time.monotonic()
            if self._last_frame_t is not None and now > self._last_frame_t:
                self._fps = 0.9 * self._fps + 0.1 / (now - self._last_frame_t)
            self._last_frame_t = now

            # Centre crosshair + ball marker + bounding box.
            cx, cy = w // 2, h // 2
            cv2.drawMarker(img, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
            if det.get("detected"):
                sx, sy = w / fw, h / fh
                bbox = det.get("bbox")
                if bbox is not None:
                    x1, y1 = int(bbox[0] * sx), int(bbox[1] * sy)
                    x2, y2 = int(bbox[2] * sx), int(bbox[3] * sy)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60), 2)
                px = int(w / 2 + det["dx"] * w / 2)
                py = int(h / 2 + det["dy"] * h / 2)
                cv2.drawMarker(img, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.line(img, (cx, cy), (px, py), (0, 200, 255), 1)

            # Status text, same info as the standalone tool's overlay.
            ctl = self.controller
            link = self.engine.link
            hw_txt = "SIM (no serial)" if link.simulate else "LIVE"
            pan_us, tilt_us = ctl.pulses_us()
            # Hybrid reports which detector actually fired this frame.
            source = det.get("source", mode)
            score_label = "conf" if source == "yolo" else "round"
            mode_txt = (f"{mode}({source})" if mode == "hybrid" and
                        det.get("detected") else mode)
            state = ("SWEEPING" if ctl.sweeping else
                     ("AUTO-TRACK ON" if ctl.auto_track else "manual")) \
                if ctl.engaged else "tracker (not controlled)"
            lines = [
                f"{cam_key}  servo:{hw_txt}  {self._fps:.0f}fps  "
                f"detector:{mode_txt.upper()} (y=toggle)",
                f"{state}   (t=track  p=sweep  c=centre  wasd=jog)",
                f"pan {ctl.pan_deg:+.1f} deg / {pan_us}us   "
                f"tilt {ctl.tilt_deg:.1f} deg / {tilt_us}us" if ctl.engaged else "",
                (f"ball: dx={det['dx']:.2f} dy={det['dy']:.2f} "
                 f"{score_label}={det.get('score', 0.0):.2f}"
                 if det.get("detected") else "ball: NOT DETECTED"),
            ]
            for i, text in enumerate(l for l in lines if l):
                cv2.putText(img, text, (8, 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # HSV mask thumbnail (top-right), like the standalone tool.
            # Hybrid runs HSV every frame, so its mask is live there too.
            mask = cbv.get_mask()
            if mask is not None and mode in ("hsv", "hybrid"):
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                mask_small = cv2.resize(mask_bgr, (w // 4, h // 4))
                mh, mw = mask_small.shape[:2]
                img[8:8 + mh, w - 8 - mw:w - 8] = mask_small

        self.btn_detector.configure(text=f"Detector: {mode.upper()}")
        if time.monotonic() >= self._status_hold_until:
            if not self.controller.engaged:
                self.lbl_status.configure(
                    text="engine running -- take control to drive servos"
                    if self.engine.world.running else "start the engine first",
                    text_color="gray")
            else:
                self.lbl_status.configure(text="CONTROLLING", text_color="#43a047")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.view.configure(image=self._photo)

    def shutdown(self):
        if self.controller.engaged:
            self.controller.release()
            self.btn_control.configure(text="🎮  Take Control",
                                       fg_color=["#3B8ED0", "#1F6AA5"])
