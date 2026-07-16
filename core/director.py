import math
import time


class Director:
    """Autonomous camera-switching brain for the 3-camera rig.

    Camera choice by priority:

        3  replay   just after a goal  -> top-down wide  (always interrupts)
        1  tracking a pan-tilt camera framing the ball
        0  idle     no action for a while -> top-down wide

    During tracking it favours the side camera whose end of the field the ball
    is on (with hysteresis around midfield so it doesn't flicker), and it keeps
    a broadcast rhythm: after `max_shot_s` on one side it cuts to the other side
    camera for a fresh angle. This keeps the pan-tilt cameras on air the great
    majority of the time and cutting like a live director.
    """

    def __init__(self, config, world):
        self.config = config
        self.world = world
        self._load(config)

        # Identify the fixed (top-down) camera and the pan-tilt cameras.
        self.wide_key = None
        ptz = {}
        for key, cfg in config.get("cameras", {}).items():
            if cfg.get("type") == "fixed" and self.wide_key is None:
                self.wide_key = key
            elif cfg.get("type") == "ptz":
                pos = cfg.get("position", {"x": 0, "y": 0})
                ptz[key] = pos.get("x", 0)
        if self.wide_key is None:
            keys = list(config.get("cameras", {}).keys())
            self.wide_key = keys[0] if keys else None

        # The left side camera is the one with the smaller X (nearer -X goal).
        self.ptz_keys = sorted(ptz, key=lambda k: ptz[k]) if ptz else []
        self.left_cam = self.ptz_keys[0] if self.ptz_keys else self.wide_key
        self.right_cam = self.ptz_keys[-1] if self.ptz_keys else self.wide_key
        self.side_cams = set(self.ptz_keys)

        self.current_camera = None
        self.current_priority = -1
        self.role_since = time.monotonic()
        self.celebration_until = 0.0

    def _load(self, config):
        d = config.get("director", {})
        self.enabled = d.get("enabled", True)
        self.min_dwell_s = d.get("min_dwell_s", 1.5)
        self.max_shot_s = d.get("max_shot_s", 5.0)
        self.celebration_s = d.get("goal_celebration_s", 3.5)
        self.idle_timeout_s = d.get("idle_timeout_s", 8.0)
        self.deadband = d.get("center_deadband_cm", 15)

    def reload(self):
        self._load(self.config)

    # ------------------------------------------------------------------ decide
    def decide(self, new_events):
        """Return the camera KEY to show now, or None to hold the current one."""
        if not self.enabled:
            return None
        now = time.monotonic()

        for ev in new_events:
            if ev.type == "goal_scored":
                self.celebration_until = now + self.celebration_s

        key, role, priority = self._desired(now)

        if key != self.current_camera:
            time_on = now - self.role_since
            if priority > self.current_priority or time_on >= self.min_dwell_s:
                self.current_camera = key
                self.current_priority = priority
                self.role_since = now
                self.world.director_state = role
                return key
        return None

    # -------------------------------------------------------------- internals
    def _desired(self, now):
        if now < self.celebration_until:
            return self.wide_key, "replay", 3
        if self.world.seconds_since_action() > self.idle_timeout_s:
            return self.wide_key, "idle", 0
        return self._tracking_choice(now), "tracking", 1

    def _tracking_choice(self, now):
        """Pick a pan-tilt camera to follow live play."""
        if not self.side_cams:
            return self.wide_key
        bx, _ = self.world.action_point()
        on_side = self.current_camera in self.side_cams

        # Broadcast rhythm: after a long single take, cut to the other side.
        if on_side and (now - self.role_since) >= self.max_shot_s:
            return self.right_cam if self.current_camera == self.left_cam else self.left_cam

        # Otherwise frame from the camera on the ball's end of the field, with a
        # deadband so play near the centre line doesn't cause flip-flopping.
        if bx <= -self.deadband:
            return self.left_cam
        if bx >= self.deadband:
            return self.right_cam
        return self.current_camera if on_side else self.left_cam
