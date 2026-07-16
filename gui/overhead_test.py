"""Overhead-camera bring-up test, integrated into the main GUI as a tab.

Shows the topdown camera's live feed with a colour-coded bounding box drawn
around every detected ArUco marker -- robots (team colour + name), the 4
field-corner calibration markers (cyan, labelled with their physical size),
and any unrecognised id (red) -- plus a bounding box around the ball, and
config controls for the camera + detector without leaving the app.

Unlike CamBot Test, there's no servo control here (the overhead camera is
fixed): it's a live view + configuration surface. Camera/ArUco settings
(index, dictionary, corner marker size) need "Apply & Restart" to take
effect, same convention as the existing Vision/Cameras tabs -- the capture
device and marker dictionary are only opened once, in VisionTracker.start().
Ball-detector mode and HSV parameters, on the other hand, apply live (same
mechanism as the CamBot Test tab).
"""

import time

import tkinter as tk
import customtkinter as ctk

import cv2
from PIL import Image, ImageTk

ARUCO_DICTS = [
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250", "DICT_5X5_1000",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000",
    "DICT_7X7_50", "DICT_7X7_100", "DICT_7X7_250", "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL",
]

WHITE_BALL_PRESET = ([20, 0, 255], [120, 70, 255])


class OverheadTestPanel(ctk.CTkFrame):
    """The "Overhead Test" tab: live view + marker overlay + configuration."""

    VIEW_W, VIEW_H = 760, 440

    def __init__(self, parent, config, engine, apply_restart=None):
        super().__init__(parent, fg_color="transparent")
        self.config = config
        self.engine = engine
        self.apply_restart = apply_restart   # callback: save + engine.restart()
        self.cam_key = next((k for k, c in config.get("cameras", {}).items()
                             if c.get("type") == "fixed"), "topdown")

        self._photo = None
        self._fps = 0.0
        self._last_frame_t = None
        self._status_hold_until = 0.0
        self._corner_rows = {}   # marker_id -> label widget
        self._show_grid = True   # coordinate-grid overlay toggle

        self.pack(fill="both", expand=True)
        self._build()

    # -------------------------------------------------------------- layout
    def _build(self):
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=(4, 8), pady=4)

        ctk.CTkLabel(left, text="Overhead Camera -- ArUco markers + ball",
                     font=("Arial", 13)).pack(pady=(0, 6))
        self.view = tk.Label(left, bg="#101216", width=self.VIEW_W, height=self.VIEW_H)
        self.view.pack()
        self.lbl_status = ctk.CTkLabel(left, text="", text_color="gray")
        self.lbl_status.pack(pady=6)

        row = ctk.CTkFrame(left, fg_color="transparent")
        row.pack(pady=2)
        self.btn_detector = ctk.CTkButton(row, text="Detector: -", width=140,
                                          command=self._toggle_detector)
        self.btn_detector.pack(side="left", padx=4)
        self.btn_grid = ctk.CTkButton(row, text="Grid: ON", width=110,
                                      command=self._toggle_grid)
        self.btn_grid.pack(side="left", padx=4)

        # A coordinate-mapping warning banner (e.g. swapped corner markers) --
        # hidden until the tracker reports a problem.
        self.lbl_coord_warn = ctk.CTkLabel(left, text="", text_color="#ff7043",
                                           wraplength=self.VIEW_W, justify="left")
        self.lbl_coord_warn.pack(pady=(2, 0))

        right = ctk.CTkScrollableFrame(self, width=300)
        right.pack(side="right", fill="y", padx=(0, 4), pady=4)

        self._build_camera_section(right)
        self._build_image_section(right)
        self._build_hsv_section(right)
        self._build_corners_section(right)
        self._build_legend(right)

    def _build_camera_section(self, parent):
        ctk.CTkLabel(parent, text="Overhead Camera Config",
                     font=("Arial", 14, "bold")).pack(pady=(10, 2), padx=10, anchor="w")

        def field(label, widget_factory):
            row = ctk.CTkFrame(parent, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=3)
            ctk.CTkLabel(row, text=label, width=110, anchor="w").pack(side="left")
            widget = widget_factory(row)
            widget.pack(side="left", fill="x", expand=True)
            return widget

        self.cam_index_entry = field("Camera index", lambda p: ctk.CTkEntry(p, width=100))
        self.cam_index_entry.insert(0, str(self.config.get(f"cameras.{self.cam_key}.capture_index", 0)))

        self.dict_combo = field("ArUco dict", lambda p: ctk.CTkComboBox(
            p, values=ARUCO_DICTS, width=140))
        self.dict_combo.set(self.config.get("vision.aruco_dict", "DICT_4X4_50"))

        self.corner_size_entry = field("Corner size (cm)", lambda p: ctk.CTkEntry(p, width=100))
        self.corner_size_entry.insert(0, str(self.config.get("vision.corner_marker_cm", 6)))

        ctk.CTkButton(parent, text="↻  Apply & Restart", fg_color="#00695c",
                      command=self._apply_camera_settings).pack(pady=(6, 4), padx=10, fill="x")
        ctk.CTkLabel(parent, text="Restarts the whole engine (same as the global "
                     "Apply & Restart) -- the capture device is only opened once.",
                     text_color="gray", wraplength=270, justify="left"
                     ).pack(padx=10, pady=(0, 8))

    def _build_image_section(self, parent):
        ctk.CTkLabel(parent, text="Image Adjustment",
                     font=("Arial", 14, "bold")).pack(pady=(6, 2), padx=10, anchor="w")
        ctk.CTkLabel(parent, text="Applied live to the feed before marker/ball "
                     "detection -- useful if lighting is uneven or too dim/bright.",
                     text_color="gray", wraplength=270, justify="left"
                     ).pack(padx=10, pady=(0, 4))

        brightness, contrast = self.engine.vision.get_image_params()
        self._img_sliders = {}

        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=2)
        lbl = ctk.CTkLabel(row, text=f"Brightness: {brightness:g}", width=120, anchor="w")
        lbl.pack(side="left")
        slider = ctk.CTkSlider(row, from_=-100, to=100, number_of_steps=200, width=120,
                               command=self._on_brightness)
        slider.set(brightness)
        slider.pack(side="left")
        self._img_sliders["brightness"] = (slider, lbl)

        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=10, pady=2)
        lbl = ctk.CTkLabel(row, text=f"Contrast: {contrast:.2f}", width=120, anchor="w")
        lbl.pack(side="left")
        slider = ctk.CTkSlider(row, from_=0.2, to=3.0, number_of_steps=280, width=120,
                               command=self._on_contrast)
        slider.set(contrast)
        slider.pack(side="left")
        self._img_sliders["contrast"] = (slider, lbl)

        ctk.CTkButton(parent, text="↺  Reset", fg_color="#616161",
                      command=self._reset_image).pack(pady=(6, 4), padx=10, fill="x")
        ctk.CTkButton(parent, text="\U0001F4BE  Save Image Settings to Config",
                      fg_color="#00695c",
                      command=self._save_image).pack(pady=4, padx=10, fill="x")
        self.lbl_image_status = ctk.CTkLabel(parent, text="", text_color="#66bb6a")
        self.lbl_image_status.pack(pady=(2, 8))

    def _build_hsv_section(self, parent):
        ctk.CTkLabel(parent, text="HSV Calibration",
                     font=("Arial", 14, "bold")).pack(pady=(6, 2), padx=10, anchor="w")

        lower, upper, min_circ, _min_area = self._current_hsv()
        self._sliders = {}
        for name, maxv, init in (("H lo", 179, lower[0]), ("S lo", 255, lower[1]),
                                 ("V lo", 255, lower[2]), ("H hi", 179, upper[0]),
                                 ("S hi", 255, upper[1]), ("V hi", 255, upper[2]),
                                 ("Min Round x100", 100, int(round(min_circ * 100)))):
            frame = ctk.CTkFrame(parent, fg_color="transparent")
            frame.pack(fill="x", padx=10, pady=2)
            lbl = ctk.CTkLabel(frame, text=f"{name}: {init}", width=120, anchor="w")
            lbl.pack(side="left")
            slider = ctk.CTkSlider(frame, from_=0, to=maxv, number_of_steps=maxv,
                                   width=120,
                                   command=lambda v, n=name: self._on_slider(n, v))
            slider.set(init)
            slider.pack(side="left")
            self._sliders[name] = (slider, lbl)

        ctk.CTkButton(parent, text="⚪  White-Ball Preset",
                      command=self._preset_white).pack(pady=(8, 4), padx=10, fill="x")
        ctk.CTkButton(parent, text="\U0001F4BE  Save HSV to Config", fg_color="#00695c",
                      command=self._save_hsv).pack(pady=4, padx=10, fill="x")
        self.lbl_hsv_status = ctk.CTkLabel(parent, text="", text_color="#66bb6a")
        self.lbl_hsv_status.pack(pady=(2, 8))

    def _build_corners_section(self, parent):
        ctk.CTkLabel(parent, text="Field Corner Markers",
                     font=("Arial", 14, "bold")).pack(pady=(6, 2), padx=10, anchor="w")
        self.lbl_calibration = ctk.CTkLabel(parent, text="calibration: -", anchor="w")
        self.lbl_calibration.pack(padx=10, anchor="w")
        for cfg in self.config.get("vision.field_corners", []):
            mid = cfg.get("marker_id")
            row = ctk.CTkFrame(parent, fg_color="transparent")
            row.pack(fill="x", padx=10, pady=1)
            ctk.CTkLabel(row, text=f"id {mid}  ({cfg.get('x', 0):.0f}, "
                        f"{cfg.get('y', 0):.0f}) cm", anchor="w", width=180
                        ).pack(side="left")
            dot = ctk.CTkLabel(row, text="●", text_color="#616161", width=20)
            dot.pack(side="left")
            self._corner_rows[mid] = dot

    def _build_legend(self, parent):
        ctk.CTkLabel(parent, text="Legend", font=("Arial", 14, "bold")
                     ).pack(pady=(10, 2), padx=10, anchor="w")
        for text, color in (("Robot -- team colour, name shown", "#e0e0e0"),
                            ("Corner marker -- cyan, id + size", "#00dcff"),
                            ("Unrecognised id -- red", "#ff5252"),
                            ("Ball -- green box + crosshair", "#3cdc3c"),
                            ("Benched-team robot -- dimmed colour", "#707070")):
            ctk.CTkLabel(parent, text=f"■ {text}", text_color=color,
                        anchor="w", wraplength=270, justify="left"
                        ).pack(padx=10, pady=1, anchor="w")

    # ------------------------------------------------------------- helpers
    def _current_hsv(self):
        lower, upper, min_area, min_circ = self.engine.vision.get_hsv_params()
        return lower, upper, min_circ, min_area

    def _slider_values(self):
        get = lambda n: int(round(self._sliders[n][0].get()))
        lower = [get("H lo"), get("S lo"), get("V lo")]
        upper = [get("H hi"), get("S hi"), get("V hi")]
        return lower, upper, get("Min Round x100") / 100.0

    def _flash_status(self, text, color="#66bb6a", hold_s=3.0):
        self.lbl_status.configure(text=text, text_color=color)
        self._status_hold_until = time.monotonic() + hold_s

    # ------------------------------------------------------------- actions
    def _toggle_detector(self):
        current = self.engine.vision.get_detector_mode()
        cycle = ["hybrid", "yolo", "hsv"]
        i = (cycle.index(current) + 1) % len(cycle) if current in cycle else 0
        self.engine.vision.set_detector_mode(cycle[i])

    def _toggle_grid(self):
        self._show_grid = not self._show_grid
        self.btn_grid.configure(text=f"Grid: {'ON' if self._show_grid else 'OFF'}")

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

    def _on_brightness(self, value):
        value = int(round(value))
        self._img_sliders["brightness"][1].configure(text=f"Brightness: {value}")
        self.engine.vision.set_image_params(brightness=value)

    def _on_contrast(self, value):
        self._img_sliders["contrast"][1].configure(text=f"Contrast: {value:.2f}")
        self.engine.vision.set_image_params(contrast=value)

    def _reset_image(self):
        self._img_sliders["brightness"][0].set(0)
        self._img_sliders["brightness"][1].configure(text="Brightness: 0")
        self._img_sliders["contrast"][0].set(1.0)
        self._img_sliders["contrast"][1].configure(text="Contrast: 1.00")
        self.engine.vision.set_image_params(brightness=0, contrast=1.0)

    def _save_image(self):
        brightness, contrast = self.engine.vision.get_image_params()
        self.config.set("vision.brightness", brightness)
        self.config.set("vision.contrast", contrast)
        self.config.save_config()
        self.lbl_image_status.configure(text="Saved ✓")
        self.after(2500, lambda: self.lbl_image_status.configure(text=""))

    def _push_hsv(self):
        lower, upper, min_circ = self._slider_values()
        self.engine.vision.set_hsv_params(lower, upper, min_circularity=min_circ)

    def _save_hsv(self):
        lower, upper, min_circ = self._slider_values()
        self.config.set("vision.ball.hsv_lower", lower)
        self.config.set("vision.ball.hsv_upper", upper)
        self.config.set("vision.ball.min_circularity", min_circ)
        self.config.save_config()
        self.lbl_hsv_status.configure(text="Saved ✓")
        self.after(2500, lambda: self.lbl_hsv_status.configure(text=""))

    def _apply_camera_settings(self):
        try:
            idx = int(self.cam_index_entry.get().strip())
        except ValueError:
            self._flash_status("Camera index must be an integer", "#e53935")
            return
        try:
            size_cm = float(self.corner_size_entry.get().strip())
        except ValueError:
            self._flash_status("Corner size must be a number", "#e53935")
            return
        self.config.set(f"cameras.{self.cam_key}.capture_index", idx)
        self.config.set("vision.aruco_dict", self.dict_combo.get())
        self.config.set("vision.corner_marker_cm", size_cm)
        if self.apply_restart is not None:
            self.apply_restart()
        self._flash_status("Applied -- engine restarted ✓")

    # ------------------------------------------------------------ rendering
    def update_view(self):
        """Called from the app's poll loop while this tab is selected."""
        vision = self.engine.vision
        frame = vision.get_frame()

        import numpy as np
        w, h = self.VIEW_W, self.VIEW_H
        if frame is None:
            img = np.full((h, w, 3), (24, 26, 30), dtype=np.uint8)
            msg = ("NO SIGNAL -- start the engine (real mode) to open the "
                   "overhead camera" if not self.engine.world.running else "NO SIGNAL")
            cv2.putText(img, msg, (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (80, 80, 200), 1, cv2.LINE_AA)
            mode = self.engine.vision.get_detector_mode()
        else:
            fh, fw = frame.shape[:2]
            sx, sy = w / fw, h / fh
            img = cv2.resize(frame, (w, h))

            now = time.monotonic()
            if self._last_frame_t is not None and now > self._last_frame_t:
                self._fps = 0.9 * self._fps + 0.1 / (now - self._last_frame_t)
            self._last_frame_t = now

            markers = vision.get_markers()
            track = vision.get_tracking_data()
            robot_coords = track.get("robots", {}) or {}

            # Field coordinate grid + corner wireframe, drawn under the markers
            # so the marker boxes/labels stay legible on top.
            if self._show_grid:
                self._draw_field_grid(img, sx, sy, frame.shape, vision, markers)
            # Faint goal detection zones -- exactly the rectangles that score a
            # goal (WorldState.goal_zone_cm), so what you see is what triggers.
            self._draw_goal_zones(img, sx, sy, frame.shape, vision)

            for m in markers:
                pts = np.array([[int(x * sx), int(y * sy)] for x, y in m["corners"]],
                               np.int32)
                cv2.polylines(img, [pts], True, m["color"], 2)
                label = f"{m['id']}: {m['label']}"
                cv2.putText(img, label, (pts[:, 0].min(), max(12, pts[:, 1].min() - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, m["color"], 1, cv2.LINE_AA)
                # Live field coordinate under each robot marker -- the whole
                # point of this tab is confirming these read sanely.
                if m["kind"] == "robot":
                    rc = robot_coords.get(m["id"]) or robot_coords.get(str(m["id"]))
                    if rc is not None:
                        self._draw_coord_label(img, pts, sx, sy, rc["x"], rc["y"],
                                               m["color"])

            det = vision.get_ball_detection()
            mode = det.get("mode", "-")
            source = det.get("source") or mode
            if det.get("detected"):
                bbox = det.get("bbox")
                if bbox is not None:
                    x1, y1 = int(bbox[0] * sx), int(bbox[1] * sy)
                    x2, y2 = int(bbox[2] * sx), int(bbox[3] * sy)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60), 2)
                px, py = int(det["px"] * sx), int(det["py"] * sy)
                cv2.drawMarker(img, (px, py), (60, 220, 60), cv2.MARKER_CROSS, 18, 2)
                score_label = "conf" if source == "yolo" else "round"
                cv2.putText(img, f"ball {score_label}={det.get('score', 0):.2f}",
                            (px + 10, py), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                            (60, 220, 60), 1, cv2.LINE_AA)
                ball = track.get("ball")
                if ball is not None:
                    cv2.putText(img, f"({ball['x']:.0f}, {ball['y']:.0f})cm",
                                (px + 10, py + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                (60, 220, 60), 1, cv2.LINE_AA)

            calibrated, visible, total = vision.get_calibration_status()
            cal_txt = f"CALIBRATED ({visible}/{total})" if calibrated \
                else f"NOT CALIBRATED ({visible}/{total} corners)"
            cal_color = (80, 220, 80) if calibrated else (60, 60, 220)
            mode_txt = f"{mode}({source})" if mode == "hybrid" and det.get("detected") else mode
            lines = [
                f"{self._fps:.0f}fps  {fw}x{fh}  detector:{mode_txt.upper()}",
                cal_txt,
            ]
            for i, text in enumerate(lines):
                col = cal_color if i == 1 else (255, 255, 255)
                cv2.putText(img, text, (8, 20 + i * 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, col, 1, cv2.LINE_AA)

            mask = vision.get_mask()
            if mask is not None and mode in ("hsv", "hybrid"):
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                mask_small = cv2.resize(mask_bgr, (w // 5, h // 5))
                mh, mw = mask_small.shape[:2]
                img[8:8 + mh, w - 8 - mw:w - 8] = mask_small

            self._update_corner_rows(markers)
            calibrated, visible, total = vision.get_calibration_status()
            self.lbl_calibration.configure(
                text=f"calibration: {'OK' if calibrated else 'NOT CALIBRATED'} "
                     f"({visible}/{total} corners seen)",
                text_color="#43a047" if calibrated else "#e53935")
            warn = vision.get_calibration_warning() if calibrated else None
            self.lbl_coord_warn.configure(text=f"⚠ {warn}" if warn else "")

        self.btn_detector.configure(text=f"Detector: {mode.upper()}")
        if time.monotonic() >= self._status_hold_until:
            running = self.engine.world.running
            self.lbl_status.configure(
                text="live" if running and frame is not None else
                     ("engine running, no frame yet" if running else "engine stopped"),
                text_color="gray")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.view.configure(image=self._photo)

    def _draw_coord_label(self, img, pts, sx, sy, fx, fy, color):
        """Draw a robot's live field coordinate just below its marker box."""
        x = int(pts[:, 0].min())
        y = int(pts[:, 1].max()) + 14
        cv2.putText(img, f"({fx:.0f}, {fy:.0f})cm", (x, min(self.VIEW_H - 2, y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _draw_field_grid(self, img, sx, sy, frame_shape, vision, markers):
        """Project the field coordinate system into the image: a cm grid,
        emphasized boundary + centre lines, and an origin/axis gizmo. It uses
        the tracker's own pixel<->field mapping, so if the grid doesn't line up
        with the physical field the coordinates are wrong -- an at-a-glance
        check of the whole coordinate system. Also draws the literal wireframe
        connecting the four corner markers.
        """
        import numpy as np
        L = self.config.get("field.length_cm", 300)
        W = self.config.get("field.width_cm", 200)
        halfL, halfW = L / 2.0, W / 2.0
        step = 30.0

        def ticks(half):
            vals, k = [0.0], step
            while k < half - 1e-6:
                vals += [k, -k]
                k += step
            vals += [half, -half]
            return sorted(set(vals))

        # Each grid line as a pair of field-cm endpoints (a homography maps a
        # straight line to a straight line, so 2 points per line is exact).
        segs = []   # (p1_cm, p2_cm, is_boundary, is_centre)
        for x in ticks(halfL):
            segs.append(((x, -halfW), (x, halfW),
                         abs(abs(x) - halfL) < 1e-6, abs(x) < 1e-6))
        for y in ticks(halfW):
            segs.append(((-halfL, y), (halfL, y),
                         abs(abs(y) - halfW) < 1e-6, abs(y) < 1e-6))

        pts = [p for s in segs for p in (s[0], s[1])]
        proj, calibrated = vision.field_to_image(pts, frame_shape)
        if proj:
            for i, s in enumerate(segs):
                p1 = (int(proj[2 * i][0] * sx), int(proj[2 * i][1] * sy))
                p2 = (int(proj[2 * i + 1][0] * sx), int(proj[2 * i + 1][1] * sy))
                if s[2]:        # boundary
                    col, th = (100, 240, 100), 2
                elif s[3]:      # centre line
                    col, th = (210, 210, 210), 1
                else:           # minor grid
                    col, th = (70, 115, 70), 1
                cv2.line(img, p1, p2, col, th, cv2.LINE_AA)

            gizmo, _ = vision.field_to_image([(0.0, 0.0), (30.0, 0.0), (0.0, 30.0)],
                                             frame_shape)
            if gizmo:
                o = (int(gizmo[0][0] * sx), int(gizmo[0][1] * sy))
                xa = (int(gizmo[1][0] * sx), int(gizmo[1][1] * sy))
                ya = (int(gizmo[2][0] * sx), int(gizmo[2][1] * sy))
                cv2.arrowedLine(img, o, xa, (0, 0, 230), 2, tipLength=0.3)
                cv2.arrowedLine(img, o, ya, (0, 220, 220), 2, tipLength=0.3)
                cv2.putText(img, "+X", (xa[0] + 4, xa[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 230), 1, cv2.LINE_AA)
                cv2.putText(img, "+Y", (ya[0] + 4, ya[1] + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 220), 1, cv2.LINE_AA)
                cv2.circle(img, o, 4, (255, 255, 255), -1)
                cv2.putText(img, "(0,0)", (o[0] + 6, o[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            if not calibrated:
                cv2.putText(img, "grid approx (uncalibrated)", (8, self.VIEW_H - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 160, 230), 1, cv2.LINE_AA)

        # Literal wireframe between the four corner markers, walked in the order
        # their field corners are configured -- a bowtie here means two markers
        # are swapped (the tracker also flags this as a coordinate warning).
        centers = {m["id"]: m["center"] for m in markers if m["kind"] == "corner"}
        order = [c.get("marker_id") for c in self.config.get("vision.field_corners", [])]
        poly = [centers[mid] for mid in order if mid in centers]
        if len(poly) >= 2:
            px = np.array([[int(x * sx), int(y * sy)] for x, y in poly], np.int32)
            cv2.polylines(img, [px], len(poly) == len(order), (255, 220, 0), 1,
                          cv2.LINE_AA)

    def _draw_goal_zones(self, img, sx, sy, frame_shape, vision):
        """Draw each goal's detection rectangle faintly, projected through the
        same field<->pixel mapping the tracker uses. This is literally the zone
        WorldState.goal_zone_cm scores on, so it doubles as a check that goals
        will register where you expect."""
        import numpy as np
        world = self.engine.world
        for side, col in (("left", (240, 120, 80)), ("right", (80, 160, 240))):
            x_min, x_max, y_min, y_max = world.goal_zone_cm(side)
            corners = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
            proj, _ = vision.field_to_image(corners, frame_shape)
            if len(proj) < 4:
                continue
            poly = np.array([[int(x * sx), int(y * sy)] for x, y in proj], np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly], col)
            cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
            cv2.polylines(img, [poly], True, col, 1, cv2.LINE_AA)
            cx = int(poly[:, 0].mean())
            cy = int(poly[:, 1].mean())
            cv2.putText(img, "GOAL", (cx - 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        col, 1, cv2.LINE_AA)

    def _update_corner_rows(self, markers):
        seen = {m["id"] for m in markers if m["kind"] == "corner"}
        for mid, dot in self._corner_rows.items():
            dot.configure(text_color="#43a047" if mid in seen else "#616161")
