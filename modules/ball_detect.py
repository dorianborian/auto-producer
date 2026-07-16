import math
import time


def find_ball_hsv(frame, hsv_lower, hsv_upper, min_area=20, min_circularity=0.65):
    """Find the most soccer-ball-like blob in a BGR frame by colour + shape.

    A colour threshold alone happily matches any similarly-coloured object in
    frame -- a robot, a stray reflection, a piece of the field surround --
    not just the ball. This narrows candidates by colour first (HSV in
    range), then keeps only the ones that are actually round: a contour's
    area vs. the area of its own minimum enclosing circle gives a 0..1
    "circularity" score (1.0 = perfect circle), which cleanly rejects
    blockier shapes like a robot body or an ArUco marker square (~0.64) while
    passing real ball blobs (~0.8-0.95 even with some motion blur). Among the
    remaining candidates it picks the roundest/largest.

    For a plain white/grey ball, hue is meaningless (white has none) -- set
    hsv_lower/hsv_upper to span the full hue range and rely on low
    saturation + high value instead, e.g. [0,0,170]-[179,70,255]. A matte
    ball also rarely reads as one uniform colour once lit (shadowed side vs.
    a bright highlight), so the mask is closed (small gaps filled) as well
    as opened (small noise removed) before contours are extracted, so those
    patches merge into one solid blob instead of several small ones that
    would each fail the area/circularity checks individually.

    This is inherently limited: it's still just colour + roundness, so it
    can be fooled by anything similarly pale and round-ish (glare, a light
    fixture reflection). See YoloBallDetector for a learned-shape detector
    that doesn't depend on colour tuning at all.

    Returns ((px, py, radius_px, circularity), mask); the first element is
    None if nothing matched.
    """
    import cv2
    import numpy as np

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_score = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        circle_area = math.pi * radius * radius
        if circle_area <= 0:
            continue
        circularity = area / circle_area
        if circularity < min_circularity:
            continue
        score = circularity * area
        if score > best_score:
            best_score = score
            best = (cx, cy, radius, circularity)
    return best, mask


class HsvBallDetector:
    """Stateful wrapper around find_ball_hsv with a uniform .detect()
    interface, so callers don't need to know which detector they're using."""

    def __init__(self, hsv_lower, hsv_upper, min_area=20, min_circularity=0.65):
        self.hsv_lower = hsv_lower
        self.hsv_upper = hsv_upper
        self.min_area = min_area
        self.min_circularity = min_circularity
        self.last_mask = None   # HSV threshold mask from the last detect(), for UI display
        self.last_bbox = None   # (x1, y1, x2, y2) px of the last detection

    @property
    def available(self):
        return True   # cv2 is a hard dependency of the whole vision stack already

    def detect(self, frame):
        """Returns (px, py, radius_px, circularity) or None."""
        result, mask = find_ball_hsv(frame, self.hsv_lower, self.hsv_upper,
                                     self.min_area, self.min_circularity)
        self.last_mask = mask
        if result is None:
            self.last_bbox = None
        else:
            px, py, radius, _ = result
            self.last_bbox = (px - radius, py - radius, px + radius, py + radius)
        return result


# COCO class id for "sports ball" -- covers any round sports ball (soccer,
# basketball, tennis, ...) without needing a custom-trained/labelled dataset.
_COCO_SPORTS_BALL = 32


class YoloBallDetector:
    """Ball detector backed by a YOLO object-detection model (Ultralytics).

    Recognises the ball by learned shape/texture rather than a hand-tuned
    colour range, so it doesn't need HSV calibration and isn't fooled by
    other pale/round things the way colour thresholding can be. Uses a
    COCO-pretrained model's "sports ball" class out of the box; point
    yolo_model at a custom-trained .pt file for better accuracy on your
    specific ball if needed.

    The model is loaded lazily on first use (not in __init__, so
    constructing this before the capture thread starts doesn't stall
    startup) and cached for the life of this instance -- loading is
    expensive, inference on an already-loaded model is not. One instance is
    meant to be owned by a single camera's capture loop; each camera gets
    its own so their inference calls can run concurrently instead of
    serialising through a shared model.

    Requires `pip install ultralytics`. If that's not installed, or the
    model fails to load (e.g. no internet on first run to fetch the
    weights), `available` is False and `detect()` always returns None --
    callers should fall back to HsvBallDetector in that case.
    """

    def __init__(self, model_path="yolo11m.pt", confidence=0.30, imgsz=640,
                 device="auto", half=True):
        self.model_path = model_path
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = device        # "auto" resolves to cuda when available
        self.half = half            # FP16 inference (GPU only; ignored on CPU)
        self.last_mask = None   # no mask concept for YOLO; kept for interface parity
        self.last_confidence = 0.0
        self.last_bbox = None   # (x1, y1, x2, y2) px of the last detection
        self._model = None
        self._failed = False

    def _load(self):
        if self._model is not None or self._failed:
            return
        try:
            import torch
            from ultralytics import YOLO
            if self.device == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.device != "cuda":
                self.half = False   # FP16 is a GPU feature
            self._model = YOLO(self.model_path)
            self._predict_kwargs = dict(imgsz=self.imgsz, device=self.device,
                                        verbose=False)
            if self.half:
                self._predict_kwargs["quantize"] = "fp16"
            # Warm up once so the first real frame doesn't stall the capture
            # loop on CUDA context creation / kernel compilation.
            import numpy as np
            self._model.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8),
                                **self._predict_kwargs)
            print(f"[BallDetect] Loaded YOLO model '{self.model_path}' on "
                  f"{self.device}{' (fp16)' if self.half else ''}.")
        except Exception as exc:
            self._failed = True
            self._model = None
            print(f"[BallDetect] Could not load YOLO model '{self.model_path}' ({exc}); "
                 f"falling back to HSV detection. Run `pip install ultralytics` "
                 f"(and ensure {self.model_path} can be downloaded/found) to enable YOLO.")

    @property
    def available(self):
        self._load()
        return self._model is not None

    def detect(self, frame):
        """Returns (px, py, radius_px, confidence) or None."""
        self._load()
        if self._model is None:
            return None
        results = self._model.predict(frame, conf=self.confidence,
                                       classes=[_COCO_SPORTS_BALL],
                                       **self._predict_kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            self.last_bbox = None
            return None
        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].tolist()
        conf = float(boxes.conf[best_idx])
        self.last_confidence = conf
        self.last_bbox = (x1, y1, x2, y2)
        px, py = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        radius = ((x2 - x1) + (y2 - y1)) / 4.0
        return px, py, radius, conf


class HybridBallDetector:
    """HSV first, YOLO as backup -- the default detector.

    Measured on this rig's real cameras: the COCO-pretrained YOLO barely
    recognises the miniature ball on the toy field (best confidence ~0.07 vs
    a 0.3 threshold -- COCO's "sports ball" is full-size balls in real-world
    photos), while HSV + roundness found it reliably, even partially cut off
    at the frame edge. So HSV runs first every frame (it's also ~1ms), and
    YOLO only gets a shot when HSV comes up empty (glare washing out the
    threshold, ball half-shadowed, etc.). If a custom-trained model is ever
    dropped in via vision.ball.yolo_model, this ordering still works -- YOLO
    then rescues exactly the frames HSV can't handle.

    last_source says which detector produced the last hit, so UIs can label
    the score correctly (roundness vs confidence).
    """

    def __init__(self, hsv, yolo=None):
        self.hsv = hsv
        self.yolo = yolo
        self.last_source = "hsv"

    @property
    def available(self):
        return True

    @property
    def last_mask(self):
        return self.hsv.last_mask

    @property
    def last_bbox(self):
        if self.last_source == "yolo" and self.yolo is not None:
            return self.yolo.last_bbox
        return self.hsv.last_bbox

    @property
    def last_confidence(self):
        return self.yolo.last_confidence if self.yolo is not None else 0.0

    def detect(self, frame):
        """Returns (px, py, radius_px, score) or None; score is roundness
        when HSV hit (last_source "hsv"), confidence when YOLO did ("yolo")."""
        result = self.hsv.detect(frame)
        if result is not None:
            self.last_source = "hsv"
            return result
        if self.yolo is not None and self.yolo.available:
            result = self.yolo.detect(frame)
            if result is not None:
                self.last_source = "yolo"
                return result
        return None


class BallTracker:
    """ROI-tracking wrapper around a detector: fast lock-on + spatial gating.

    Once the ball has been seen, the next frame is searched only in a region
    of interest around where the ball is *predicted* to be (last position +
    velocity). This is both faster (fewer pixels reach the detector, and for
    YOLO the crop is effectively a zoom-in, so a small/distant ball fills far
    more of the model's input resolution) and more robust (a similar-looking
    object across the field can't steal the lock, because it's never inside
    the ROI).

    Misses fall back to a full-frame search *in the same call*, so a fast
    ball that outruns the ROI is re-acquired immediately rather than a frame
    late. A periodic full-frame pass (every `full_every` frames) guards
    against the degenerate case where something ball-like inside the ROI
    keeps the lock while the real ball is elsewhere. After `lost_timeout_s`
    without any detection the velocity estimate is stale, so prediction stops
    and every frame is full-frame until the ball is found again.

    Exposes the same interface as the wrapped detector (.detect/.available/
    .last_mask/.last_bbox), with coordinates always in full-frame pixels.
    """

    def __init__(self, detector, roi_scale=12.0, min_roi_px=224,
                 lost_timeout_s=0.6, full_every=45):
        self.detector = detector
        self.roi_scale = roi_scale        # ROI side length, in ball radii
        self.min_roi_px = min_roi_px      # never shrink the ROI below this
        self.lost_timeout_s = lost_timeout_s
        self.full_every = full_every
        self.last_bbox = None
        self._frames = 0
        self._px = None                   # last (x, y) detection, full-frame px
        self._vel = (0.0, 0.0)            # px/s estimate for prediction
        self._radius = 10.0
        self._t = 0.0                     # monotonic time of last detection

    @property
    def available(self):
        return self.detector.available

    @property
    def last_mask(self):
        return self.detector.last_mask

    @property
    def last_confidence(self):
        return getattr(self.detector, "last_confidence", 0.0)

    @property
    def last_source(self):
        return getattr(self.detector, "last_source", None)

    def detect(self, frame):
        """Returns (px, py, radius_px, score) in full-frame pixels, or None."""
        now = time.monotonic()
        h, w = frame.shape[:2]
        self._frames += 1

        tracking = self._px is not None and (now - self._t) <= self.lost_timeout_s
        if tracking and self._frames % self.full_every != 0:
            dt = now - self._t
            pred_x = self._px[0] + self._vel[0] * dt
            pred_y = self._px[1] + self._vel[1] * dt
            # The ROI is always square, kept square at frame edges by
            # shifting instead of truncating. This isn't cosmetic: every
            # distinct input aspect ratio makes CUDA re-tune kernels on its
            # first YOLO inference (~1s stall). A square crop letterboxes to
            # one fixed tensor shape, so that cost is paid exactly once (at
            # model warm-up) instead of every time the ball nears an edge.
            side = int(2 * max(self.min_roi_px / 2.0,
                               self._radius * self.roi_scale / 2.0))
            side = min(side, w, h)
            x0 = int(max(0, min(w - side, pred_x - side / 2)))
            y0 = int(max(0, min(h - side, pred_y - side / 2)))
            result = self.detector.detect(frame[y0:y0 + side, x0:x0 + side])
            if result is not None:
                return self._accept(result, x0, y0, now)
            # ROI miss -- fall through to a full-frame search right away.

        result = self.detector.detect(frame)
        if result is not None:
            return self._accept(result, 0, 0, now)
        if self._px is not None and (now - self._t) > self.lost_timeout_s:
            self._px = None
            self._vel = (0.0, 0.0)
        self.last_bbox = None
        return None

    def _accept(self, result, off_x, off_y, now):
        px, py, radius, score = result
        px, py = px + off_x, py + off_y
        if self._px is not None:
            dt = now - self._t
            if 0.0 < dt < 0.5:
                # EMA'd velocity so one noisy detection doesn't fling the ROI.
                vx, vy = (px - self._px[0]) / dt, (py - self._px[1]) / dt
                self._vel = (0.6 * self._vel[0] + 0.4 * vx,
                             0.6 * self._vel[1] + 0.4 * vy)
            else:
                self._vel = (0.0, 0.0)
        self._px = (px, py)
        self._radius = radius
        self._t = now
        bbox = self.detector.last_bbox
        self.last_bbox = None if bbox is None else (
            bbox[0] + off_x, bbox[1] + off_y, bbox[2] + off_x, bbox[3] + off_y)
        return px, py, radius, score


def make_hsv_detector(config):
    ball_cfg = config.get("vision.ball", {})
    return HsvBallDetector(
        ball_cfg.get("hsv_lower", [0, 0, 170]),
        ball_cfg.get("hsv_upper", [179, 70, 255]),
        ball_cfg.get("min_area_px", 20),
        ball_cfg.get("min_circularity", 0.65),
    )


def make_yolo_detector(config):
    ball_cfg = config.get("vision.ball", {})
    return YoloBallDetector(
        ball_cfg.get("yolo_model", "yolo11m.pt"),
        ball_cfg.get("yolo_confidence", 0.30),
        ball_cfg.get("yolo_imgsz", 640),
        ball_cfg.get("yolo_device", "auto"),
        ball_cfg.get("yolo_half", True),
    )


def make_ball_detector(config, tracked=True):
    """Build the ball detector selected by config: vision.ball.detector.

    "hybrid" (default): HSV first, YOLO as backup -- see HybridBallDetector
    for why that ordering wins on this rig. "yolo": YOLO only, falling back
    to HSV if ultralytics isn't installed or the model can't load. "hsv":
    HSV only, never touches YOLO.

    With tracked=True (default) the detector is wrapped in a BallTracker for
    ROI lock-on -- see BallTracker for why that's both faster and more robust.
    """
    ball_cfg = config.get("vision.ball", {})
    mode = ball_cfg.get("detector", "hybrid")
    if mode == "hsv":
        detector = make_hsv_detector(config)
    elif mode == "yolo":
        detector = make_yolo_detector(config)
        if not detector.available:
            detector = make_hsv_detector(config)
    else:
        # YOLO loads lazily inside the hybrid, on the first frame HSV misses.
        detector = HybridBallDetector(make_hsv_detector(config),
                                      make_yolo_detector(config))
    return BallTracker(detector) if tracked else detector
