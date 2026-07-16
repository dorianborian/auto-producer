import math
import time
import threading


def _hex_to_bgr(h):
    h = (h or "").lstrip("#")
    if len(h) != 6:
        return (255, 255, 255)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# Colours (BGR) for markers that aren't a configured robot or field corner.
_CORNER_COLOR = (255, 220, 0)     # cyan-ish -- field calibration markers
_UNKNOWN_COLOR = (0, 0, 255)      # red -- an id nobody recognises

# Smoothing factor for each corner marker's pixel position before it feeds
# the homography (see _update_homography). Closer to 1 = smoother/slower.
# This is what keeps the pixel->field mapping stable frame to frame -- see
# the big comment in _update_homography for why it matters so much here.
_CORNER_EMA = 0.85


class VisionTracker:
    """Tracks robots (ArUco markers) and the ball on the field.

    Real mode uses an OpenCV VideoCapture: it detects ArUco markers, maps each
    marker id to a robot, and finds the ball with the configured detector
    (modules/ball_detect.py -- HSV-first hybrid by default, falling back to
    YOLO on frames HSV misses). Image points are mapped to field centimetres
    via a homography built from reference markers placed at known field
    corners (config: vision.field_corners). Without calibration it falls back
    to scaling normalised image coordinates to the field so the system is
    still usable.

    Like CamBotVision, the ball detector mode ("hybrid"/"yolo"/"hsv") and HSV
    parameters can be switched live -- this is what the GUI's Overhead Test
    tab drives. get_markers() exposes per-marker overlay data (bounding
    corners, id, and what the id represents) for that tab's bounding-box view.

    Simulation mode pulls robot/ball positions from a shared MatchSimulator.
    """

    def __init__(self, config, simulator=None):
        self.config = config
        self.simulate = config.simulate("vision")
        self.simulator = simulator

        self.camera_index = config.get("cameras.topdown.capture_index", 0)
        self.field = config.get("field", {})

        # Marker ids that are robots vs field-corner calibration markers.
        self._robots = {r["marker_id"]: r for r in config.get("robots", [])}
        self._robot_ids = set(self._robots.keys())
        self._corners_cfg = {c["marker_id"]: c
                             for c in config.get("vision.field_corners", [])}
        self._corner_ids = set(self._corners_cfg.keys())
        self._corner_px_ema = {}    # marker_id -> smoothed (x, y) px, see _update_homography

        self._brightness = config.get("vision.brightness", 0)
        self._contrast = config.get("vision.contrast", 1.0)

        self._cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._data = {"robots": {}, "ball": None}
        self._frame = None
        self._homography = None
        self._calib_warning = None  # human-readable coordinate-sanity warning
        self._markers = []          # overlay data for the Overhead Test tab
        self._corners_visible = 0
        self._detection = {"detected": False}
        self._mask = None

        # All detector modes exist so the mode can be flipped live without a
        # model reload; each gets its own ROI tracker (trackers hold motion
        # state, so they can't be shared across detectors). Same pattern as
        # modules/cambot_vision.py.
        self._hsv = None            # inner HsvBallDetector (for live param tuning)
        self._detectors = {}        # mode -> BallTracker
        self._mode = config.get("vision.ball.detector", "hybrid")
        if self._mode not in ("hybrid", "yolo", "hsv"):
            self._mode = "hybrid"

    # ------------------------------------------------------------- lifecycle
    def start(self):
        if self.simulate:
            print("[Vision] Simulation mode - using match simulator.")
            return
        try:
            import cv2
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap or not self._cap.isOpened():
                raise RuntimeError(f"Top-down camera index {self.camera_index} not available")
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            print(f"[Vision] ArUco tracker started on top-down camera {self.camera_index}.")
        except Exception as exc:
            print(f"[Vision] Could not start camera ({exc}); falling back to simulation.")
            self.simulate = True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        print("[Vision] Stopped.")

    def get_tracking_data(self):
        if self.simulate and self.simulator is not None:
            return self.simulator.vision_payload()
        with self._lock:
            return {"robots": dict(self._data["robots"]), "ball": self._data["ball"]}

    def get_frame(self):
        """Latest raw BGR frame, or None (used by the multiview renderer so it
        doesn't have to open a second capture on the same device -- most
        drivers won't allow two concurrent opens of one camera)."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def get_ball_bbox(self):
        """(x1, y1, x2, y2) px of the last ball detection in the raw frame,
        or None (used by the multiview renderer to draw the bounding box)."""
        with self._lock:
            return self._detection.get("bbox")

    def get_ball_detection(self):
        """Full detection detail for the Overhead Test tab: {"detected",
        "dx", "dy", "px", "py", "radius", "bbox", "score", "mode", "source",
        "t"}. bbox is (x1, y1, x2, y2) in frame pixels, or None."""
        with self._lock:
            return dict(self._detection)

    def get_mask(self):
        """Latest HSV threshold mask (grayscale), or None."""
        with self._lock:
            return None if self._mask is None else self._mask.copy()

    def get_markers(self):
        """Per-marker overlay data for the last frame: a list of
        {"id", "kind" ("robot"/"corner"/"unknown"), "label", "color" (BGR),
        "team", "corners" (4 (x,y) px points), "center" (x, y)}."""
        with self._lock:
            return list(self._markers)

    def get_calibration_status(self):
        """(homography_calibrated, corners_visible, corners_total)."""
        with self._lock:
            return (self._homography is not None, self._corners_visible,
                    len(self._corners_cfg))

    def get_calibration_warning(self):
        """A message describing a detected coordinate-mapping problem (e.g.
        corner markers seen in a self-intersecting order, which yields the
        twisted/odd field coordinates), or None when the mapping looks sane."""
        with self._lock:
            return self._calib_warning

    def get_homography(self):
        """The current pixel->field homography (3x3 np array), or None."""
        with self._lock:
            return None if self._homography is None else self._homography.copy()

    def field_to_image(self, pts_cm, shape=None):
        """Inverse of _to_field: map field-cm points to raw-frame pixels.

        Returns (list_of_(x, y)_px, calibrated_bool). Uses the homography
        inverse when calibrated so the drawn coordinate grid lands on exactly
        the same mapping the tracker uses for robot/ball positions; otherwise
        falls back to the same linear normalisation _to_field uses, so a grid
        still draws (flagged approximate) before calibration.
        """
        import numpy as np
        with self._lock:
            H = None if self._homography is None else self._homography.copy()
            frame_shape = shape
            if frame_shape is None and self._frame is not None:
                frame_shape = self._frame.shape
        if H is not None:
            try:
                h_inv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                h_inv = None
            if h_inv is not None:
                import cv2
                arr = np.array([[[float(x), float(y)]] for x, y in pts_cm],
                               dtype="float32")
                out = cv2.perspectiveTransform(arr, h_inv).reshape(-1, 2)
                return [(float(x), float(y)) for x, y in out], True
        if frame_shape is None:
            return [], False
        h, w = frame_shape[:2]
        L = self.field.get("length_cm", 300)
        W = self.field.get("width_cm", 200)
        return [((fx / L + 0.5) * w, (fy / W + 0.5) * h) for fx, fy in pts_cm], False

    # ----------------------------------------------------------- image tuning
    def set_image_params(self, brightness=None, contrast=None):
        """Live-tune brightness/contrast applied to every frame before
        detection (drives the Overhead Test tab's sliders)."""
        if brightness is not None:
            self._brightness = brightness
        if contrast is not None:
            self._contrast = contrast

    def get_image_params(self):
        return self._brightness, self._contrast

    # -------------------------------------------------------- detector control
    def set_detector_mode(self, mode):
        """Switch between "hybrid", "yolo" and "hsv" live. Returns the mode
        actually in effect -- "yolo" is refused (stays on current) if the
        model isn't loadable."""
        if mode == "yolo":
            self._build_detectors()
            det = self._detectors.get("yolo")
            if det is None or not det.available:
                print("[Vision] YOLO unavailable -- staying on "
                      f"{self._mode}. `pip install ultralytics` to enable it.")
                return self._mode
        if mode in ("hybrid", "yolo", "hsv"):
            self._mode = mode
        return self._mode

    def get_detector_mode(self):
        return self._mode

    def set_hsv_params(self, lower, upper, min_area=None, min_circularity=None):
        """Live-tune the HSV detector (drives the GUI calibration sliders)."""
        if self._hsv is None:
            return
        self._hsv.hsv_lower = list(lower)
        self._hsv.hsv_upper = list(upper)
        if min_area is not None:
            self._hsv.min_area = min_area
        if min_circularity is not None:
            self._hsv.min_circularity = min_circularity

    def get_hsv_params(self):
        if self._hsv is None:
            from modules.ball_detect import make_hsv_detector
            self._hsv = make_hsv_detector(self.config)
        return (list(self._hsv.hsv_lower), list(self._hsv.hsv_upper),
                self._hsv.min_area, self._hsv.min_circularity)

    def _build_detectors(self):
        if self._detectors:
            return
        from modules.ball_detect import (BallTracker, HybridBallDetector,
                                         make_hsv_detector, make_yolo_detector)
        if self._hsv is None:
            self._hsv = make_hsv_detector(self.config)
        self._detectors["hsv"] = BallTracker(self._hsv)
        yolo = make_yolo_detector(self.config)
        self._detectors["hybrid"] = BallTracker(HybridBallDetector(self._hsv, yolo))
        if yolo.available:
            self._detectors["yolo"] = BallTracker(yolo)
        elif self._mode == "yolo":
            self._mode = "hybrid"

    # ------------------------------------------------------------- real path
    def _capture_loop(self):
        import cv2
        import numpy as np

        dict_name = self.config.get("vision.aruco_dict", "DICT_4X4_50")
        aruco = cv2.aruco
        aruco_dict = aruco.getPredefinedDictionary(getattr(aruco, dict_name))

        def _tuned_params(params):
            # A wide (~120 deg) FOV lens has real barrel distortion, which
            # bends what should be straight marker edges -- especially near
            # the corners/edges of frame, exactly where the field-corner
            # calibration markers have to sit. The default polygon-approx
            # tolerance rejects quads that curved that much, so relax it;
            # sub-pixel corner refinement then keeps the *accepted* corners
            # as precise as possible, since the calibration homography is
            # only as good as those 4 points.
            params.polygonalApproxAccuracyRate = 0.06   # default 0.03
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            params.adaptiveThreshWinSizeMax = 53         # default 23
            return params

        # Support both old and new OpenCV ArUco APIs.
        try:
            params = _tuned_params(aruco.DetectorParameters())
            detector = aruco.ArucoDetector(aruco_dict, params)
            detect = lambda g: detector.detectMarkers(g)
        except AttributeError:  # OpenCV < 4.7
            params = _tuned_params(aruco.DetectorParameters_create())
            detect = lambda g: aruco.detectMarkers(g, aruco_dict, parameters=params)

        self._build_detectors()

        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                continue
            if self._brightness != 0 or self._contrast != 1.0:
                frame = cv2.convertScaleAbs(frame, alpha=self._contrast,
                                            beta=self._brightness)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detect(gray)

            centers = {}
            marker_pts = {}
            if ids is not None:
                for marker_corners, marker_id in zip(corners, ids.flatten()):
                    c = marker_corners.reshape(4, 2)
                    centers[int(marker_id)] = c.mean(axis=0)
                    marker_pts[int(marker_id)] = c

            self._update_homography(centers, frame.shape)

            robots = {}
            markers = []
            match_teams = set(self.config.get("match.teams", []) or [])
            for mid, px in centers.items():
                c = marker_pts[mid]
                corners_px = [(float(x), float(y)) for x, y in c]

                if mid in self._corner_ids:
                    cfg = self._corners_cfg[mid]
                    size = self.config.get("vision.corner_marker_cm", 6)
                    markers.append({
                        "id": mid, "kind": "corner",
                        "label": f"C{mid} ({size:g}cm)",
                        "color": _CORNER_COLOR, "team": None,
                        "corners": corners_px, "center": (float(px[0]), float(px[1])),
                    })
                    continue

                if self._robot_ids and mid not in self._robot_ids:
                    markers.append({
                        "id": mid, "kind": "unknown", "label": f"id {mid}",
                        "color": _UNKNOWN_COLOR, "team": None,
                        "corners": corners_px, "center": (float(px[0]), float(px[1])),
                    })
                    continue

                fx, fy = self._to_field(px, frame.shape)
                # Heading from the marker's first edge (corner0 -> corner1).
                f0 = self._to_field(c[0], frame.shape)
                f1 = self._to_field(c[1], frame.shape)
                heading = math.degrees(math.atan2(f1[1] - f0[1], f1[0] - f0[0]))
                robots[mid] = {"x": fx, "y": fy, "heading": heading}

                robot = self._robots.get(mid, {})
                team = robot.get("team")
                color = _hex_to_bgr(robot.get("color", "#ffffff"))
                # Dim benched (not in the current match) robots, same
                # convention as the field-view canvas in gui/app.py.
                if match_teams and team not in match_teams:
                    color = tuple(int(v * 0.4) for v in color)
                markers.append({
                    "id": mid, "kind": "robot",
                    "label": robot.get("name", f"id {mid}"),
                    "color": color, "team": team,
                    "corners": corners_px, "center": (float(px[0]), float(px[1])),
                })

            ball, detection = self._detect_ball(frame)

            with self._lock:
                self._data = {"robots": robots, "ball": ball}
                self._frame = frame
                self._markers = markers
                self._corners_visible = len(self._corner_ids & centers.keys())
                self._detection = detection
                # HSV runs every frame in hybrid mode too, so its mask is live.
                self._mask = (self._detectors[self._mode].last_mask
                             if self._mode in ("hsv", "hybrid") else None)

    def _update_homography(self, centers, shape):
        """Build a pixel->field homography from configured reference markers.

        The homography is solved fresh from just 4 points every time this
        runs -- there's no least-squares averaging to fall back on, so any
        per-frame pixel jitter in a corner marker's detected centre goes
        straight into the transform. On a wide (~120 deg) FOV lens the
        corner markers sit in the most distorted part of the image, which is
        exactly where ArUco corner detection is noisiest -- a few pixels of
        jitter there can swing the *extrapolated* field position of things
        far from those corners (the ball at mid-field, say) by a huge
        amount, since a small change in a homography's basis vectors is
        amplified with distance from the reference points. That's what was
        causing robots/ball to appear to teleport frame to frame (and, from
        the resulting huge frame-to-frame position deltas, to register as
        absurd "kick" speeds in the event log).

        Fixing it here rather than smoothing the output field coordinates:
        smoothing positions after the fact would lag genuine fast motion
        (the ball actually moving); smoothing the *calibration input*
        instead only damps the camera-static corner markers, which
        shouldn't be moving frame to frame at all, so there's no real
        motion to lag.
        """
        import cv2
        import numpy as np

        src, dst, ids = [], [], []
        for mid, cfg in self._corners_cfg.items():
            if mid not in centers:
                continue
            raw = centers[mid]
            prev = self._corner_px_ema.get(mid)
            smoothed = raw if prev is None else (_CORNER_EMA * prev + (1 - _CORNER_EMA) * raw)
            self._corner_px_ema[mid] = smoothed
            src.append(smoothed)
            dst.append([cfg["x"], cfg["y"]])
            ids.append(mid)
        if len(src) >= 4:
            # Sanity-check the physical layout before trusting the transform:
            # if the corner markers, walked in the order their field
            # coordinates are configured, trace a self-intersecting ("bowtie")
            # quad, then two markers are swapped/misplaced -- the #1 cause of
            # the wildly-off field coordinates seen on the real rig. The
            # homography would still solve, but map the field interior to a
            # folded region, so flag it instead of silently using it.
            self._calib_warning = self._check_corner_layout(src, dst, ids)
            H, _ = cv2.findHomography(np.array(src, dtype="float32"),
                                      np.array(dst, dtype="float32"))
            if H is not None:
                self._homography = H

    @staticmethod
    def _seg_cross(a, b, c, d):
        """True if segment ab properly intersects segment cd."""
        def ccw(p, q, r):
            return (r[1] - p[1]) * (q[0] - p[0]) - (q[1] - p[1]) * (r[0] - p[0])
        d1, d2 = ccw(c, d, a), ccw(c, d, b)
        d3, d4 = ccw(a, b, c), ccw(a, b, d)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    def _check_corner_layout(self, src, dst, ids):
        """Return a warning string if the corner markers (ordered by their
        configured field coordinates) form a self-intersecting quad -- i.e.
        two markers are physically swapped -- else None.

        Only the 4-corner case is validated; with a different corner count the
        homography is already degenerate/handled elsewhere.
        """
        if len(src) != 4:
            return None
        # Order the detected pixel points by going around the field rectangle
        # (by their configured field coords), so a correct layout gives a
        # simple quad and a swap gives a bowtie.
        order = sorted(range(4), key=lambda i: math.atan2(dst[i][1], dst[i][0]))
        p = [tuple(float(v) for v in src[i]) for i in order]
        oid = [ids[i] for i in order]
        # A simple quad's non-adjacent edges never cross; a bowtie's do.
        if self._seg_cross(p[0], p[1], p[2], p[3]):
            return (f"Corner markers {oid[0]}/{oid[1]} vs {oid[2]}/{oid[3]} look "
                    "swapped -- field coordinates will be twisted. Check each "
                    "marker id is at the field corner configured in Vision.")
        if self._seg_cross(p[1], p[2], p[3], p[0]):
            return (f"Corner markers {oid[1]}/{oid[2]} vs {oid[3]}/{oid[0]} look "
                    "swapped -- field coordinates will be twisted. Check each "
                    "marker id is at the field corner configured in Vision.")
        return None

    def _to_field(self, px, shape):
        import numpy as np
        if self._homography is not None:
            pt = np.array([[px]], dtype="float32")
            import cv2
            out = cv2.perspectiveTransform(pt, self._homography)[0][0]
            return float(out[0]), float(out[1])
        # Fallback: scale normalised image coords to field dimensions.
        h, w = shape[:2]
        L = self.field.get("length_cm", 300)
        W = self.field.get("width_cm", 200)
        fx = (px[0] / w - 0.5) * L
        fy = (px[1] / h - 0.5) * W
        return fx, fy

    def _detect_ball(self, frame):
        """Returns ({"x","y"} field coords or None, full detection detail
        dict for overlay rendering)."""
        now = time.monotonic()
        empty = {"detected": False, "dx": 0.0, "dy": 0.0, "px": 0, "py": 0,
                 "radius": 0, "bbox": None, "score": 0.0, "mode": self._mode,
                 "source": None, "t": now}
        ball_cfg = self.config.get("vision.ball", {})
        if not ball_cfg.get("track", True):
            return None, empty

        detector = self._detectors.get(self._mode) or self._detectors.get("hsv")
        if detector is None:
            return None, empty
        result = detector.detect(frame)
        if result is None:
            return None, empty

        px_x, px_y, radius, score = result
        fx, fy = self._to_field((px_x, px_y), frame.shape)
        h, w = frame.shape[:2]
        bbox = detector.last_bbox
        detection = {
            "detected": True, "dx": (px_x / w - 0.5) * 2.0, "dy": (px_y / h - 0.5) * 2.0,
            "px": px_x, "py": px_y, "radius": radius,
            "bbox": None if bbox is None else tuple(bbox),
            "score": score, "mode": self._mode,
            "source": detector.last_source or self._mode, "t": now,
        }
        return {"x": fx, "y": fy}, detection
