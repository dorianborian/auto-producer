import os
import math
import numpy as np


def _load_sprite(name):
    """Load an RGBA sprite from gui/assets, returning a BGRA array or None."""
    import cv2
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "gui", "assets", name)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[Feeds] sprite not found: {path}")
        return None
    if img.ndim == 3 and img.shape[2] == 3:   # add opaque alpha if missing
        alpha = np.full(img.shape[:2] + (1,), 255, dtype=img.dtype)
        img = np.concatenate([img, alpha], axis=2)
    return img


def _hex_to_bgr(h):
    h = h.lstrip("#")
    if len(h) != 6:
        return (255, 255, 255)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


class FeedRenderer:
    """Produces a live image for each camera feed.

    In simulation it renders a synthetic 3D view of the field per camera using a
    simple pinhole projection: the top-down camera holds a fixed wide shot,
    while each pan-tilt camera looks *at the ball*, so its feed visibly tracks
    the action with perspective and zoom. In real mode it pulls frames from
    whichever module already owns that camera's capture device (VisionTracker
    for the overhead camera, CamBotVision for each CamBot) rather than opening
    a second handle on the same index -- most drivers don't allow concurrent
    opens of one physical camera, which otherwise shows up as intermittent
    grab-frame failures on both handles.
    """

    def __init__(self, config, world, simulator=None, cambot_vision=None, vision=None):
        self.config = config
        self.world = world
        self.simulator = simulator
        self.simulate = config.simulate("vision")
        self.cambot_vision = cambot_vision or {}
        self.vision = vision

        field = config.get("field", {})
        self.L = field.get("length_cm", 300)
        self.W = field.get("width_cm", 200)
        self.halfL, self.halfW = self.L / 2, self.W / 2
        self.goal_w = field.get("goal_left", {}).get("width_cm", 60)

        objects = config.get("objects", {})
        self.ball_cm = objects.get("ball_diameter_cm", 10)
        self.robot_cm = objects.get("robot_size_cm", 16)
        self.ball_sprite = _load_sprite("soccer-ball.png")
        # Per-team robot sprites, falling back to the generic one.
        default_robot = _load_sprite("robot.png")
        red = _load_sprite("red-robot.png")
        blue = _load_sprite("blue-robot.png")
        self.robot_sprites = {
            "red": red if red is not None else default_robot,
            "blue": blue if blue is not None else default_robot,
            "default": default_robot,
        }

        # Per-camera 3D placement + behaviour for the synthetic renderer.
        self.render_cfg = {}
        for key, cfg in config.get("cameras", {}).items():
            pos = cfg.get("position", {})
            if cfg.get("type") == "fixed":
                self.render_cfg[key] = {
                    "pos": (pos.get("x", 0.0),
                            pos.get("y", -self.halfW * 0.5),
                            cfg.get("height_cm", max(self.L, self.W) * 1.2)),
                    "fov": 70.0, "follow": False,
                }
            else:
                self.render_cfg[key] = {
                    "pos": (pos.get("x", 0.0), pos.get("y", 0.0),
                            cfg.get("height_cm", 120)),
                    "fov": 52.0, "follow": True,
                }

        self._captures = {}   # capture_index -> cv2.VideoCapture (real mode)

    # ------------------------------------------------------------------- main
    def render(self, cam_key, w, h, snap, clean=False):
        """Render one camera's feed.

        clean=True produces a broadcast-clean frame for the web program
        element: no debug annotations, border, or detection boxes, and (for
        pan-tilt cameras in real mode) the digital pan/zoom crop that used to
        be applied inside OBS is applied here instead.
        """
        if self.simulate:
            return self._render_synthetic(cam_key, w, h, snap, clean)
        return self._render_real(cam_key, w, h, snap, clean)

    # -------------------------------------------------------------- synthetic
    def _render_synthetic(self, cam_key, w, h, snap, clean=False):
        rc = self.render_cfg.get(cam_key)
        img = np.full((h, w, 3), (24, 26, 30), dtype=np.uint8)
        if rc is None:
            return img

        cam = np.array(rc["pos"], dtype=float)
        ball = snap["ball"]
        if rc["follow"] and ball["visible"]:
            target = np.array([ball["x"], ball["y"], 0.0])
        else:
            target = np.array([0.0, 0.0, 0.0])

        cam_state = snap["cameras"].get(cam_key, {})
        zoom = cam_state.get("zoom", 1.0) if rc["follow"] else 1.0

        right, up, fwd = self._basis(cam, target)
        focal = (0.5 * w) / math.tan(math.radians(rc["fov"] / 2)) * zoom

        def project(p):
            rel = np.array([p[0], p[1], p[2]]) - cam
            z = float(np.dot(rel, fwd))
            if z <= 1.0:
                return None
            sx = w / 2 + focal * float(np.dot(rel, right)) / z
            sy = h / 2 - focal * float(np.dot(rel, up)) / z
            return (sx, sy, z)

        self._draw_ground(img, project)
        self._draw_actors(img, project, snap, focal)
        if not clean:
            self._annotate(img, cam_key, cam_state, snap)
            self._border(img, snap["active_camera"] == cam_key)
        return img

    def _basis(self, cam, target):
        fwd = target - cam
        n = np.linalg.norm(fwd)
        fwd = fwd / n if n else np.array([0.0, 0.0, -1.0])
        world_up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, world_up)
        n = np.linalg.norm(right)
        right = right / n if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, fwd)
        return right, up, fwd

    def _draw_ground(self, img, project):
        import cv2
        corners = [(-self.halfL, -self.halfW), (self.halfL, -self.halfW),
                   (self.halfL, self.halfW), (-self.halfL, self.halfW)]
        pts = [project((x, y, 0)) for x, y in corners]
        if all(p is not None for p in pts):
            poly = np.array([[int(p[0]), int(p[1])] for p in pts], np.int32)
            cv2.fillPoly(img, [poly], (40, 110, 45))
            cv2.polylines(img, [poly], True, (150, 210, 150), 2)
        a = project((0, -self.halfW, 0))
        b = project((0, self.halfW, 0))
        if a and b:
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     (90, 160, 95), 1)
        for gx in (-self.halfL, self.halfL):
            g0 = project((gx, -self.goal_w / 2, 0))
            g1 = project((gx, self.goal_w / 2, 0))
            if g0 and g1:
                cv2.line(img, (int(g0[0]), int(g0[1])), (int(g1[0]), int(g1[1])),
                         (240, 240, 240), 4)

    def _draw_actors(self, img, project, snap, focal):
        import cv2
        actors = []
        for r in snap["robots"].values():
            if r["visible"]:
                actors.append(("robot", r))
        if snap["ball"]["visible"]:
            actors.append(("ball", snap["ball"]))

        projected = []
        for kind, a in actors:
            p = project((a["x"], a["y"], 0))
            if p:
                projected.append((p[2], kind, a, p))
        # Painter's algorithm: far first.
        projected.sort(key=lambda t: -t[0])

        for z, kind, a, p in projected:
            sx, sy = int(p[0]), int(p[1])
            # Perspective pixel size from the real-world object size.
            if kind == "ball":
                size = focal * self.ball_cm / z
                if not self._blit(img, self.ball_sprite, sx, sy, size):
                    rad = max(3, int(size / 2))
                    cv2.circle(img, (sx, sy), rad, (60, 120, 255), -1)
                    cv2.circle(img, (sx, sy), rad, (255, 255, 255), 1)
            else:
                size = focal * self.robot_cm / z
                team = str(a.get("team", "")).lower()
                sprite = self.robot_sprites.get(team, self.robot_sprites["default"])
                if not self._blit(img, sprite, sx, sy, size):
                    rad = max(5, int(size / 2))
                    col = _hex_to_bgr(a.get("color", "#ffffff"))
                    cv2.circle(img, (sx, sy), rad, col, -1)
                    cv2.circle(img, (sx, sy), rad, (255, 255, 255), 1)
                cv2.putText(img, a["name"], (sx - int(size / 2),
                            sy - int(size / 2) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                            cv2.LINE_AA)

    def _blit(self, dst, sprite, cx, cy, target_px):
        """Alpha-composite a BGRA sprite onto dst, centred at (cx, cy).

        The sprite is scaled so its width is `target_px` pixels. Returns False
        if there is no sprite (so the caller can draw a fallback shape).
        """
        import cv2
        if sprite is None:
            return False
        h0, w0 = sprite.shape[:2]
        tw = max(2, int(target_px))
        th = max(2, int(target_px * h0 / w0))
        # Guard against absurd sizes when an object is very close.
        tw, th = min(tw, 2000), min(th, 2000)
        resized = cv2.resize(sprite, (tw, th), interpolation=cv2.INTER_AREA)

        x0, y0 = int(cx - tw / 2), int(cy - th / 2)
        dh, dw = dst.shape[:2]
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(dw, x0 + tw), min(dh, y0 + th)
        if dx1 <= dx0 or dy1 <= dy0:
            return True   # fully off-screen, nothing to draw
        sw, sh = dx1 - dx0, dy1 - dy0
        src = resized[sy0:sy0 + sh, sx0:sx0 + sw]
        alpha = src[:, :, 3:4].astype(float) / 255.0
        region = dst[dy0:dy1, dx0:dx1]
        dst[dy0:dy1, dx0:dx1] = (alpha * src[:, :, :3] +
                                 (1 - alpha) * region).astype(np.uint8)
        return True

    def _annotate(self, img, cam_key, cam_state, snap):
        import cv2
        name = self.config.get(f"cameras.{cam_key}.name", cam_key)
        cv2.putText(img, name, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if cam_state.get("active"):
            cv2.putText(img, "PROGRAM", (10, 42), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (60, 60, 255), 2, cv2.LINE_AA)
        h = img.shape[0]
        if "pan" in cam_state:
            txt = (f"pan {cam_state['pan']:.0f}  tilt {cam_state['tilt']:.0f}  "
                   f"zoom {cam_state.get('zoom', 1):.1f}x")
            cv2.putText(img, txt, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (200, 200, 200), 1, cv2.LINE_AA)

    def _border(self, img, active):
        import cv2
        h, w = img.shape[:2]
        color = (0, 0, 255) if active else (70, 70, 70)
        thick = 6 if active else 2
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, thick)

    def _apply_digital_ptz(self, frame, cam_state):
        """Crop a raw frame to the camera's virtual pan/zoom framing.

        Uses the same normalised centre (cx, cy) + zoom the tracker writes into
        WorldState -- the crop OBS used to perform via apply_virtual_ptz, moved
        into the renderer now that the web program element is the compositor.
        """
        zoom = max(1.0, float(cam_state.get("zoom", 1.0)))
        if zoom <= 1.001:
            return frame
        h, w = frame.shape[:2]
        cx = float(cam_state.get("cx", 0.5))
        cy = float(cam_state.get("cy", 0.5))
        vw, vh = w / zoom, h / zoom
        left = min(max(cx * w - vw / 2, 0.0), w - vw)
        top = min(max(cy * h - vh / 2, 0.0), h - vh)
        x0, y0, x1, y1 = int(left), int(top), int(left + vw), int(top + vh)
        crop = frame[y0:y1, x0:x1]
        return crop if crop.size else frame

    # ------------------------------------------------------------------- real
    def _render_real(self, cam_key, w, h, snap, clean=False):
        import cv2
        cbv = self.cambot_vision.get(cam_key)
        is_vision_cam = (self.vision is not None
                        and self.config.get(f"cameras.{cam_key}.type") != "ptz")
        detection = None
        bbox = None
        if cbv is not None:
            # CamBots already own their capture device (for ball tracking);
            # reuse its frames instead of opening a second handle on the same
            # camera index, which most drivers won't allow concurrently.
            frame = cbv.get_frame()
            detection = cbv.get_detection()
            if detection.get("detected"):
                bbox = detection.get("bbox")
        elif is_vision_cam:
            # Same reasoning as above: the overhead/topdown camera is already
            # owned by VisionTracker (ArUco + ball detection); reuse its
            # frames instead of a second VideoCapture on the same index.
            frame = self.vision.get_frame()
            bbox = self.vision.get_ball_bbox()
        else:
            idx = self.config.get(f"cameras.{cam_key}.capture_index", 0)
            cap = self._captures.get(idx)
            if cap is None:
                cap = cv2.VideoCapture(idx)
                self._captures[idx] = cap
            frame = None
            if cap and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    frame = None

        if frame is None:
            img = np.full((h, w, 3), (24, 26, 30), dtype=np.uint8)
            cv2.putText(img, "NO SIGNAL", (w // 2 - 70, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 200), 2)
        elif clean:
            # Broadcast-clean path for the web program element: scale to the
            # output size, no overlays. Only the pan-tilt CamBots get the
            # digital pan/zoom crop -- the fixed overhead camera always stays
            # fully uncropped and unzoomed on the program stream.
            if self.config.get(f"cameras.{cam_key}.type") == "ptz":
                frame = self._apply_digital_ptz(frame, snap["cameras"].get(cam_key, {}))
            img = cv2.resize(frame, (w, h))
        else:
            fh, fw = frame.shape[:2]
            img = cv2.resize(frame, (w, h))
            # Bounding box from the detector, scaled from raw-frame pixels to
            # the display size.
            if bbox is not None:
                sx, sy = w / fw, h / fh
                x1, y1 = int(bbox[0] * sx), int(bbox[1] * sy)
                x2, y2 = int(bbox[2] * sx), int(bbox[3] * sy)
                cv2.rectangle(img, (x1, y1), (x2, y2), (60, 220, 60), 2)
                if detection is not None:
                    cv2.putText(img, f"ball {detection.get('score', 0):.2f}",
                                (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (60, 220, 60), 1, cv2.LINE_AA)
            if detection and detection.get("detected"):
                cx = int(w / 2 + detection["dx"] * w / 2)
                cy = int(h / 2 + detection["dy"] * h / 2)
                cv2.drawMarker(img, (cx, cy), (60, 220, 60),
                               markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
        if not clean:
            self._annotate(img, cam_key, snap["cameras"].get(cam_key, {}), snap)
            self._border(img, snap["active_camera"] == cam_key)
        return img

    def release(self):
        for cap in self._captures.values():
            try:
                cap.release()
            except Exception:
                pass
        self._captures.clear()
