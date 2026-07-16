import math
import time


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _wrap180(deg):
    return (deg + 180) % 360 - 180


def _accel_step(pos, vel, target, dt, gain, max_speed, max_accel):
    """Move `pos` toward `target` under a speed- and acceleration-limited
    profile, instead of jumping straight there every tick.

    `gain` (1/s) turns a position error into a desired speed (capped at
    max_speed); the actual speed can then only change by at most
    max_accel*dt per tick, so the servo ramps up/down instead of snapping.
    This is what keeps a moving/noisy target from causing oscillation.
    """
    desired_vel = _clamp((target - pos) * gain, -max_speed, max_speed)
    max_dv = max_accel * dt
    vel = _clamp(desired_vel, vel - max_dv, vel + max_dv)
    return pos + vel * dt, vel


# Closed-loop visual servo: each CamBot aims using ONLY its own OpenCV ball
# detection (modules/cambot_vision.py), never the overhead camera. The overhead
# ball track is noisy -- feeding it into the aim made the rigs slew wildly -- so
# it's dropped from aiming entirely here. Same approach the CamBot Test tab's
# auto-track uses (and which works on the real rig): each tick, nudge the aim
# *target* toward centring the ball in the rig's own view, then ease the servo
# toward that target under the shared speed/accel profile.
_SERVO_DEADBAND = 0.05      # ignore tiny offsets -- avoids dithering on detection noise
_SERVO_FRESH_S = 0.4        # ignore detections older than this (stale/lost ball)
_VISUAL_VERIFY_TOL = 0.25   # normalised offset within which the ball counts as "centred"


class _PTZCamera:
    """Geometry + eased state for one physical pan-tilt camera."""

    def __init__(self, key, cfg):
        self.key = key
        self.name = cfg.get("name", key)
        self.scene = cfg.get("scene", key)
        self.source = cfg.get("source", self.name)

        pos = cfg.get("position", {"x": 0, "y": 0})
        self.x = pos.get("x", 0)
        self.y = pos.get("y", 0)
        self.height = cfg.get("height_cm", 55)

        self.pan_channel = cfg.get("pan_channel", 0)
        self.tilt_channel = cfg.get("tilt_channel", 1)
        # Pan is signed degrees from dead-centre (0 deg = 1500us). Tilt is
        # degrees in a 0-180 sweep where dead-centre (1500us) is 90 deg --
        # the CamBots are mounted so the servo's home pulse points the camera
        # straight down at the field.
        self.pan_center = 0.0
        self.tilt_center = 90.0
        self.pan_center_us = cfg.get("pan_center_us", 1500)
        self.tilt_center_us = cfg.get("tilt_center_us", 1500)
        self.pan_us_per_deg = cfg.get("pan_us_per_deg", 5.56)
        self.tilt_us_per_deg = cfg.get("tilt_us_per_deg", 5.56)
        self.pan_gain = cfg.get("pan_gain", 1.0)
        self.tilt_gain = cfg.get("tilt_gain", 1.0)
        self.pan_lo, self.pan_hi = cfg.get("pan_range", [-90, 90])
        self.tilt_lo, self.tilt_hi = cfg.get("tilt_range", [0, 180])
        zoom = cfg.get("zoom", {})
        self.zoom_min = zoom.get("min", 1.0)
        self.zoom_max = zoom.get("max", 2.2)

        # Reference bearing/depression toward the field centre (its rest aim).
        center_dist = math.hypot(self.x, self.y) or 1.0
        self.center_bearing = math.degrees(math.atan2(-self.y, -self.x))
        self.center_depression = math.degrees(math.atan2(self.height, center_dist))

        # Eased live state (position + angular velocity, deg and deg/s).
        self.pan = float(self.pan_center)
        self.tilt = float(self.tilt_center)
        self.pan_vel = 0.0
        self.tilt_vel = 0.0
        self.zoom = self.zoom_min
        self.last_seen = 0.0    # monotonic time this rig last saw the ball itself

    def target_angles(self, bx, by):
        dx, dy = bx - self.x, by - self.y
        dist = math.hypot(dx, dy)
        bearing = math.degrees(math.atan2(dy, dx))
        pan = self.pan_center + _wrap180(bearing - self.center_bearing) * self.pan_gain
        depression = math.degrees(math.atan2(self.height, max(dist, 1.0)))
        tilt = self.tilt_center + (depression - self.center_depression) * self.tilt_gain
        pan = _clamp(pan, self.pan_lo, self.pan_hi)
        tilt = _clamp(tilt, self.tilt_lo, self.tilt_hi)
        return pan, tilt, dist

    def step(self, t_pan, t_tilt, dt, gain, max_speed, max_accel):
        """Advance pan/tilt one tick toward (t_pan, t_tilt) under the shared
        speed/acceleration limit, then clamp to the mechanical range."""
        self.pan, self.pan_vel = _accel_step(self.pan, self.pan_vel, t_pan, dt,
                                             gain, max_speed, max_accel)
        self.tilt, self.tilt_vel = _accel_step(self.tilt, self.tilt_vel, t_tilt, dt,
                                               gain, max_speed, max_accel)
        self.pan = _clamp(self.pan, self.pan_lo, self.pan_hi)
        self.tilt = _clamp(self.tilt, self.tilt_lo, self.tilt_hi)

    def pulses_us(self):
        """Convert the current eased pan/tilt degrees to PCA9685 pulse widths
        in microseconds, clamped to a safe hardware range. Pulses are
        proportional to the offset from each axis's own centre (pan_center=0,
        tilt_center=90), not the raw angle value."""
        pan_us = self.pan_center_us + (self.pan - self.pan_center) * self.pan_us_per_deg
        tilt_us = self.tilt_center_us + (self.tilt - self.tilt_center) * self.tilt_us_per_deg
        return _clamp(pan_us, 500, 2500), _clamp(tilt_us, 500, 2500)


class CameraTracker:
    """Drives both physical pan-tilt cameras and the active camera's zoom.

    Every tick each pan-tilt camera aims its servos at the ball (or the robot
    closest to the ball when the ball is not visible) via the shared ESP32
    link, easing smoothly. The zoom "breathes" with the play and, for whichever
    camera is live, is also applied as a virtual digital crop in OBS.
    """

    def __init__(self, config, obs, world, link, cambot_vision=None):
        self.config = config
        self.obs = obs
        self.world = world
        self.link = link
        self.cambot_vision = cambot_vision or {}

        # Motion profile for the pan/tilt servos: `tracking_gain` (1/s) turns
        # a position error into a desired speed, capped at max_speed_dps and
        # ramped under max_accel_dps2 -- lower these to slow the CamBots down
        # and smooth out overshoot/oscillation.
        self.gain = config.get("ptz.tracking_gain", 30.0)
        self.max_speed = config.get("ptz.max_speed_dps", 2400.0)
        self.max_accel = config.get("ptz.max_accel_dps2", 12000.0)
        self.zoom_smoothing = config.get("ptz.zoom_smoothing", 0.12)
        # Global on/off for autonomous tracking, toggled live from the GUI
        # sidebar -- independent of per-camera manual_override below.
        self.tracking_enabled = config.get("ptz.tracking_enabled", True)
        self._last_t = time.monotonic()

        # Visual-servo tuning (own-camera closed loop). visual_gain is degrees
        # of aim-target step per unit of normalised image offset; visual_step
        # caps that per tick so one bad detection can't fling the target far.
        self.visual_gain = config.get("ptz.visual_gain_deg", 6.0)
        self.visual_step = config.get("ptz.visual_max_step_deg", 6.0)
        # After this long with no ball in its own view, a rig eases back to its
        # home aim (pan/tilt centre) instead of sitting wherever it lost track.
        self.search_home_s = config.get("ptz.search_home_after_s", 2.0)

        self.cameras = {}
        for key, cfg in config.get("cameras", {}).items():
            if cfg.get("type") == "ptz":
                self.cameras[key] = _PTZCamera(key, cfg)

        # Camera keys under manual control (the GUI's CamBot Test tab): the
        # tracker leaves their servos alone entirely so the manual controller
        # is the only writer -- two writers on one servo channel fight.
        self.manual_override = set()

    def set_tracking_enabled(self, enabled):
        """Global on/off for autonomous tracking (sidebar toggle). Cameras
        under manual_override are unaffected either way -- this only gates
        the open-loop/visual-trim aim below."""
        self.tracking_enabled = bool(enabled)

    def set_manual(self, key, manual):
        """Hand a pan-tilt camera to (or take it back from) a manual
        controller. On release the eased state is re-synced so the tracker
        resumes from wherever the manual controller left the servos, instead
        of snapping back to its last known position."""
        cam = self.cameras.get(key)
        if cam is None:
            return
        if manual:
            self.manual_override.add(key)
        else:
            self.manual_override.discard(key)
            cam.pan_vel = cam.tilt_vel = 0.0

    def sync_manual_state(self, key, pan_deg, tilt_deg):
        """Let a manual controller report where it has driven the servos, so
        the hand-back in set_manual(key, False) is seamless."""
        cam = self.cameras.get(key)
        if cam is not None:
            cam.pan = _clamp(pan_deg, cam.pan_lo, cam.pan_hi)
            cam.tilt = _clamp(tilt_deg, cam.tilt_lo, cam.tilt_hi)

    def start(self):
        pass

    def stop(self):
        pass

    # ------------------------------------------------------------------ tick
    def update(self, active_camera):
        """Aim every pan-tilt rig from its OWN ball detection only.

        Each rig runs a proportional visual servo on the ball's offset in its
        own camera (cambot_vision), with no input from the overhead camera --
        so overhead ball-track noise can't make the rigs slew around. The
        sidebar toggle (tracking_enabled) and the CamBot Test tab's manual
        override both cleanly gate this.
        """
        now = time.monotonic()
        dt = _clamp(now - self._last_t, 0.0, 0.1)
        self._last_t = now

        any_detected = False
        servo_cmd = {}
        for key, cam in self.cameras.items():
            if key in self.manual_override:
                continue   # the CamBot Test controller owns this rig right now

            detected = verified = False
            cx, cy = 0.5, 0.5    # framing centre for the active-cam digital zoom

            if self.tracking_enabled:
                offset = self._own_offset(key, now)
                if offset is not None:
                    dx, dy = offset
                    detected = True
                    any_detected = True
                    verified = abs(dx) < _VISUAL_VERIFY_TOL and abs(dy) < _VISUAL_VERIFY_TOL
                    cam.last_seen = now
                    cx = _clamp(0.5 + dx / 2.0, 0.0, 1.0)
                    cy = _clamp(0.5 + dy / 2.0, 0.0, 1.0)
                    # Nudge the aim target toward centring the ball, then ease.
                    edx = 0.0 if abs(dx) < _SERVO_DEADBAND else dx
                    edy = 0.0 if abs(dy) < _SERVO_DEADBAND else dy
                    t_pan = _clamp(cam.pan + _clamp(edx * self.visual_gain,
                                   -self.visual_step, self.visual_step), cam.pan_lo, cam.pan_hi)
                    t_tilt = _clamp(cam.tilt + _clamp(edy * self.visual_gain,
                                    -self.visual_step, self.visual_step), cam.tilt_lo, cam.tilt_hi)
                    cam.step(t_pan, t_tilt, dt, self.gain, self.max_speed, self.max_accel)
                elif now - cam.last_seen > self.search_home_s:
                    # Lost the ball for a while -- ease back to the home aim
                    # rather than sitting wherever it lost track.
                    cam.step(cam.pan_center, cam.tilt_center, dt,
                             self.gain, self.max_speed, self.max_accel)
                else:
                    cam.pan_vel = cam.tilt_vel = 0.0   # brief dropout: hold
            else:
                cam.pan_vel = cam.tilt_vel = 0.0       # tracking off: hold position

            # Gentle zoom: punch in a touch when locked on, wide otherwise.
            z_target = cam.zoom_min
            if detected:
                z_target = cam.zoom_min + (cam.zoom_max - cam.zoom_min) * (0.55 if verified else 0.25)
            cam.zoom += (z_target - cam.zoom) * self.zoom_smoothing

            pan_us, tilt_us = cam.pulses_us()
            servo_cmd[cam.pan_channel] = pan_us
            servo_cmd[cam.tilt_channel] = tilt_us

            with self.world.lock():
                state = self.world.cameras.get(key)
                if state is not None:
                    state.update({
                        "pan": round(cam.pan, 1), "tilt": round(cam.tilt, 1),
                        "zoom": round(cam.zoom, 2), "cx": round(cx, 4),
                        "cy": round(cy, 4), "dist": 0.0,
                        "active": (key == active_camera),
                        "ball_detected": detected, "verified": verified,
                    })

        self.world.tracking_label = "Ball (CamBot)" if any_detected else "Searching"

        # Mark fixed cameras' active flag too.
        with self.world.lock():
            for key, state in self.world.cameras.items():
                if key not in self.cameras:
                    state["active"] = (key == active_camera)

        self.link.set_servos(servo_cmd)

    # -------------------------------------------------------------- helpers
    def _own_offset(self, key, now):
        """The ball's (dx, dy) offset in this rig's OWN camera view, or None if
        it doesn't currently see the ball (or the detection is stale). This is
        the sole aim input -- the overhead camera is never consulted here."""
        cbv = self.cambot_vision.get(key)
        if cbv is None:
            return None
        offset = cbv.get_ball_offset()
        if not offset.get("detected"):
            return None
        if now - offset.get("t", 0.0) > _SERVO_FRESH_S:
            return None
        return offset.get("dx", 0.0), offset.get("dy", 0.0)
