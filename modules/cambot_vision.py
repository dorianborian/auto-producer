import time
import threading


class CamBotVision:
    """Runs a CamBot's own OpenCV ball tracking, independent of the overhead
    camera, so its pan/tilt aim can be closed-loop trimmed and its position
    estimate cross-referenced against the overhead camera to verify the ball
    is actually where the overhead vision says it is.

    Real mode opens the CamBot's own OpenCV VideoCapture (capture_index) and
    finds the ball with the same detector used by the overhead tracker
    (modules/ball_detect.py, config: vision.ball.* -- YOLO by default,
    falling back to HSV colour + roundness), reporting the ball's offset
    from frame-centre as a normalised (dx, dy) in [-1, 1]. Each detector is
    wrapped in a BallTracker for ROI lock-on (faster + spatially gated).

    The detector can be switched at runtime (set_detector_mode) and the HSV
    parameters tuned live (set_hsv_params) -- this is what the GUI's CamBot
    Test tab drives for interactive calibration.

    Simulation mode has no real camera to read: it reports a detection
    whenever the shared WorldState says the ball is visible, centred (dx=dy=0)
    -- an approximation consistent with the rest of this codebase's
    simulate-mode philosophy of standing in for hardware, not modelling optics.
    """

    def __init__(self, config, cam_key, world, simulator=None):
        self.config = config
        self.cam_key = cam_key
        self.world = world
        self.simulator = simulator
        self.simulate = config.simulate("vision")

        self.capture_index = config.get(f"cameras.{cam_key}.capture_index", 0)

        self._cap = None
        self._thread = None
        self._running = False
        self._lock = threading.Lock()
        self._frame = None
        self._offset = {"detected": False, "dx": 0.0, "dy": 0.0, "t": 0.0}
        self._detection = {"detected": False}
        self._mask = None

        # All detector modes exist so the mode can be flipped live without a
        # model reload; each gets its own ROI tracker (trackers hold motion
        # state, so they can't be shared across detectors).
        self._hsv = None            # inner HsvBallDetector (for live param tuning)
        self._detectors = {}        # mode -> BallTracker
        self._mode = config.get("vision.ball.detector", "hybrid")
        if self._mode not in ("hybrid", "yolo", "hsv"):
            self._mode = "hybrid"

    # ------------------------------------------------------------- lifecycle
    def start(self):
        if self.simulate:
            return
        try:
            import cv2
            self._cap = cv2.VideoCapture(self.capture_index)
            if not self._cap or not self._cap.isOpened():
                raise RuntimeError(f"camera index {self.capture_index} not available")
            self._running = True
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            print(f"[CamBotVision:{self.cam_key}] started on camera {self.capture_index}.")
        except Exception as exc:
            print(f"[CamBotVision:{self.cam_key}] could not start camera ({exc}); "
                  f"falling back to simulation.")
            self.simulate = True

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._cap:
            self._cap.release()
            self._cap = None

    # -------------------------------------------------------- detector control
    def set_detector_mode(self, mode):
        """Switch between "hybrid", "yolo" and "hsv" live. Returns the mode
        actually in effect -- "yolo" is refused (stays on current) if the
        model isn't loadable, mirroring tools/test_cambot.py's 'y' toggle."""
        if mode == "yolo":
            self._build_detectors()
            det = self._detectors.get("yolo")
            if det is None or not det.available:
                print(f"[CamBotVision:{self.cam_key}] YOLO unavailable -- staying on "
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
        # The hybrid shares the same inner HSV instance, so live slider tuning
        # (set_hsv_params) applies to both modes at once.
        yolo = make_yolo_detector(self.config)
        self._detectors["hybrid"] = BallTracker(HybridBallDetector(self._hsv, yolo))
        if yolo.available:
            self._detectors["yolo"] = BallTracker(yolo)
        elif self._mode == "yolo":
            self._mode = "hybrid"

    # ------------------------------------------------------------------ reads
    def get_ball_offset(self):
        """Return {"detected", "dx", "dy", "t"} -- dx/dy normalised [-1, 1]
        offset of the ball from frame-centre, or detected=False."""
        if self.simulate:
            return {"detected": bool(self.world.ball.visible),
                    "dx": 0.0, "dy": 0.0, "t": time.monotonic()}
        with self._lock:
            return dict(self._offset)

    def get_detection(self):
        """Full detection detail for overlays: {"detected", "dx", "dy",
        "px", "py", "radius", "bbox", "score", "mode", "t"}. bbox is
        (x1, y1, x2, y2) in frame pixels, or None."""
        if self.simulate:
            return {"detected": bool(self.world.ball.visible), "dx": 0.0, "dy": 0.0,
                    "px": 0, "py": 0, "radius": 0, "bbox": None, "score": 0.0,
                    "mode": self._mode, "t": time.monotonic()}
        with self._lock:
            return dict(self._detection)

    def get_mask(self):
        """Latest HSV threshold mask (grayscale), or None (YOLO mode has none)."""
        with self._lock:
            return None if self._mask is None else self._mask.copy()

    def get_frame(self):
        """Latest raw BGR frame, or None (used by the multiview renderer so it
        doesn't have to open a second capture on the same device)."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    # ------------------------------------------------------------- real path
    def _capture_loop(self):
        self._build_detectors()

        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                continue

            mode = self._mode
            detector = self._detectors.get(mode) or self._detectors["hsv"]

            now = time.monotonic()
            offset = {"detected": False, "dx": 0.0, "dy": 0.0, "t": now}
            detection = {"detected": False, "dx": 0.0, "dy": 0.0, "px": 0, "py": 0,
                         "radius": 0, "bbox": None, "score": 0.0, "mode": mode, "t": now}
            result = detector.detect(frame)
            if result is not None:
                px, py, radius, score = result
                h, w = frame.shape[:2]
                dx = (px / w - 0.5) * 2.0
                dy = (py / h - 0.5) * 2.0
                offset = {"detected": True, "dx": dx, "dy": dy, "t": now}
                bbox = detector.last_bbox
                detection = {"detected": True, "dx": dx, "dy": dy,
                             "px": px, "py": py, "radius": radius,
                             "bbox": None if bbox is None else tuple(bbox),
                             "score": score, "mode": mode,
                             "source": detector.last_source or mode, "t": now}

            with self._lock:
                self._frame = frame
                self._offset = offset
                self._detection = detection
                # HSV runs every frame in hybrid mode too, so its mask is live.
                self._mask = detector.last_mask if mode in ("hsv", "hybrid") else None
