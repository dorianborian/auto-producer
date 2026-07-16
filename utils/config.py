import json
import os
import copy


class ConfigManager:
    """Loads, saves and provides access to the Auto Producer configuration.

    The config is a plain dict persisted as JSON. On load, any keys missing
    from the file are back-filled from the defaults so upgrading the schema
    never breaks an older config file.
    """

    def __init__(self, config_path):
        self.config_path = config_path
        self.config = self.load_config()
        # Ensure any newly-added default keys are present.
        self.config = self._merge_defaults(self.get_default_config(), self.config)

    # ------------------------------------------------------------------ IO
    def load_config(self):
        if not os.path.exists(self.config_path):
            return self.get_default_config()
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[Config] Failed to read {self.config_path} ({exc}); using defaults.")
            return self.get_default_config()

    def save_config(self):
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=4)
        print(f"[Config] Saved to {self.config_path}")

    # ------------------------------------------------------------- accessors
    def get(self, dotted_key, default=None):
        """Read a nested value using dotted notation, e.g. get('obs.host')."""
        node = self.config
        for part in dotted_key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def set(self, dotted_key, value):
        """Write a nested value using dotted notation, creating dicts as needed."""
        parts = dotted_key.split(".")
        node = self.config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    def simulate(self, module):
        """Resolve whether a module should simulate.

        Each module may set 'simulate' to True/False to override, or leave it
        null/absent to inherit the master 'simulation' flag.
        """
        override = self.get(f"{module}.simulate", None)
        if override is None:
            return bool(self.get("simulation", True))
        return bool(override)

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _merge_defaults(defaults, loaded):
        """Recursively fill missing keys in `loaded` from `defaults`."""
        result = copy.deepcopy(defaults)
        for key, value in loaded.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = ConfigManager._merge_defaults(result[key], value)
            else:
                result[key] = value
        return result

    # -------------------------------------------------------------- defaults
    def get_default_config(self):
        return {
            # Master simulation switch. Individual modules can override with
            # their own 'simulate' key (True/False) or leave it null to inherit.
            "simulation": True,

            "obs": {
                "host": "localhost",
                "port": 4455,
                "password": "",
                "simulate": None,
            },

            # Field geometry in centimetres. Origin (0,0) is the field centre.
            # +X runs the long axis (left goal -> right goal), +Y across it.
            # 48 in x 24 in playing surface -> 121.92 cm x 60.96 cm.
            "field": {
                "length_cm": 121.92,
                "width_cm": 60.96,
                # depth_cm extends the goal detection zone behind the goal line;
                # goal_zone_cm uses this exact rectangle for both scoring and the
                # faint zone drawn on the top-down view.
                "goal_left": {"x": -60.96, "y": 0, "width_cm": 29.2, "depth_cm": 25},
                "goal_right": {"x": 60.96, "y": 0, "width_cm": 29.2, "depth_cm": 25},
            },

            # Single ESP32-S3 over USB serial, servo-out only: it receives
            # PCA9685 pan/tilt pulse commands (microseconds) for the two CamBots.
            "esp32": {
                "serial_port": "COM3",
                "baud_rate": 115200,
                "simulate": None,
            },

            # ArUco robot tracking + HSV ball tracking on the top-down camera.
            # Robot markers use ids 1-8 (see 'robots'); the four field-corner
            # markers use ids 20-23 and are used only to build the pixel->field
            # homography so positions come out in true field centimetres.
            "vision": {
                "aruco_dict": "DICT_4X4_50",
                "simulate": None,
                # Applied to every top-down frame before marker/ball
                # detection (and shown live in the Overhead Test tab) --
                # cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness).
                # brightness: -100..100 added to every pixel. contrast: gain
                # multiplier, 1.0 = unchanged. Tune these if marker detection
                # is unreliable under harsh/uneven lighting.
                "brightness": 0,
                "contrast": 1.0,
                "ball": {
                    "track": True,
                    # "hybrid" (default): HSV colour+roundness first, YOLO as
                    # backup on frames HSV misses. Measured on this rig, the
                    # COCO-pretrained YOLO barely recognises the miniature
                    # ball (~0.07 confidence) while HSV finds it reliably --
                    # see HybridBallDetector in modules/ball_detect.py.
                    # "yolo": YOLO only (falls back to HSV if ultralytics
                    # isn't installed). "hsv": HSV only.
                    "detector": "hybrid",
                    "yolo_model": "yolo11m.pt",   # COCO-pretrained medium model,
                                                   # auto-downloaded on first use;
                                                   # point at a custom .pt to
                                                   # fine-tune on your own ball
                    "yolo_confidence": 0.3,
                    "yolo_imgsz": 640,             # inference resolution; lower = faster, less accurate
                    "yolo_device": "auto",         # "auto" = CUDA GPU if available, else CPU
                    "yolo_half": True,             # FP16 inference on GPU (~2x throughput)

                    # HSV fallback (modules/ball_detect.py: find_ball_hsv).
                    # The ball is a plain white/grey sphere -- it has no
                    # meaningful hue, so hue spans the full range (0-179) and
                    # detection instead relies on low saturation + high
                    # value. Narrowing hue for a white object can never
                    # match anything; tune S hi (raise if a dim/off-white
                    # ball isn't matching) and V lo (lower for dim lighting)
                    # instead. tools/test_cambot.py's calibration window has
                    # a 'b' preset key that sets exactly these values.
                    "hsv_lower": [20, 0, 255],
                    "hsv_upper": [120, 70, 255],
                    # Shape filter: rejects similarly-coloured non-round
                    # blobs (a robot, a field line, a glare spot) that pass
                    # the HSV threshold but aren't actually round. 1.0 =
                    # perfect circle.
                    "min_area_px": 20,
                    "min_circularity": 0.65,
                },
                "field_corners": [
                    {"marker_id": 20, "x": -60.96, "y": -30.48},   # left-near
                    {"marker_id": 21, "x": 60.96, "y": -30.48},    # right-near
                    {"marker_id": 22, "x": 60.96, "y": 30.48},     # right-far
                    {"marker_id": 23, "x": -60.96, "y": 30.48},    # left-far
                ],
                # Physical side length of the 4 field-corner ArUco markers,
                # in cm -- display-only (labels the Overhead Test tab's
                # bounding boxes), not used in the homography math.
                "corner_marker_cm": 6,
            },

            # Three physical cameras. 'topdown' is stationary (and is the vision
            # source). 'cambot1'/'cambot2' are pan-tilt rigs on the PCA9685; each
            # runs its own OpenCV ball tracking (modules/cambot_vision.py) as well
            # as computing servo angles from its own field position to follow the
            # ball. capture_index is the OpenCV device index for the live feed.
            #
            # Servo pulses are in microseconds. pan_center_us is the pulse at
            # pan=0 deg (signed +-pan_range either side of centre). tilt_center_us
            # is the pulse at tilt=90 deg, since the CamBots are mounted so
            # their tilt servo's home pulse (1500us) points the camera straight
            # down at the field -- tilt_range is 0-180 deg around that.
            # pan_us_per_deg/tilt_us_per_deg converts degrees either side of
            # each axis's centre into pulse-width offset. pan_us_per_deg is
            # negative: on this mounting a positive commanded pan angle needs
            # a *decreasing* pulse to turn the servo the correct way. Flip the
            # sign here (per camera) rather than in code if a rig is mounted
            # the other way around.
            #
            # capture_index isn't guaranteed stable across reboots/reconnects,
            # especially with virtual-camera software installed (phone-cam
            # apps, OBS Virtual Cam, etc. all register their own capture
            # devices) or with two identical camera models, which Windows
            # can't tell apart by name. Run tools/identify_camera.py to
            # confirm/reassign indices live if a feed ever looks wrong after
            # a reboot or reconnecting hardware -- it's quick.
            "cameras": {
                "topdown": {
                    "name": "Top-Down",
                    "scene": "Top Down Cam",
                    "type": "fixed",
                    "capture_index": 0,
                },
                "cambot1": {
                    "name": "CamBot-1",
                    "scene": "CamBot-1",
                    "type": "ptz",
                    "capture_index": 1,
                    # Back sideline (+Y), toward the left end of the field.
                    "position": {"x": -50, "y": 45},
                    "height_cm": 45,
                    "pan_channel": 0,
                    "tilt_channel": 1,
                    "pan_center_us": 1500, "tilt_center_us": 1500,
                    "pan_us_per_deg": -5.56, "tilt_us_per_deg": 5.56,
                    "pan_gain": 1.0, "tilt_gain": 1.0,
                    "pan_range": [-90, 90], "tilt_range": [0, 180],
                    "zoom": {"min": 1.0, "max": 2.2},
                },
                "cambot2": {
                    "name": "CamBot-2",
                    "scene": "CamBot-2",
                    "type": "ptz",
                    "capture_index": 2,
                    # Back sideline (+Y), toward the right end of the field.
                    "position": {"x": 50, "y": 45},
                    "height_cm": 45,
                    "pan_channel": 2,
                    "tilt_channel": 3,
                    "pan_center_us": 1500, "tilt_center_us": 1500,
                    "pan_us_per_deg": -5.56, "tilt_us_per_deg": 5.56,
                    "pan_gain": 1.0, "tilt_gain": 1.0,
                    "pan_range": [-90, 90], "tilt_range": [0, 180],
                    "zoom": {"min": 1.0, "max": 2.2},
                },
            },

            # Physical object sizes (cm) used for perspective sprite scaling.
            "objects": {
                "ball_diameter_cm": 10,
                "robot_size_cm": 16,
            },

            # Motion profile for the pan/tilt servos. tracking_gain (1/s)
            # turns a position error into a desired speed, capped at
            # max_speed_dps and ramped under max_accel_dps2.
            #
            # These three are set at the theoretical maximum for ZERO step-
            # response overshoot in this control law: for a step of size d,
            # this profile overshoots if max_accel < tracking_gain *
            # max_speed_dps / 2 (verified by simulation up to a 180deg step).
            # max_accel here is that critical value with a 25% margin, so
            # pushing max_speed_dps up further should be paired with a
            # proportional max_accel_dps2 increase (or the margin erodes and
            # overshoot returns) -- don't just raise max_speed_dps alone.
            #
            # This is a software/control-law analysis, not a hardware one: it
            # assumes the real servo can actually execute the commanded
            # speed/accel with no extra lag or backlash. Real hardware may
            # still hunt at these numbers if the servo/mount can't physically
            # keep up -- verify on the real CamBots with tools/test_cambot.py
            # ('p' sweep, 't' auto-track) and back off both max_speed_dps and
            # max_accel_dps2 together if any hunting shows up in reality.
            "ptz": {
                "tracking_gain": 30.0,
                "max_speed_dps": 2400.0,
                "max_accel_dps2": 12000.0,
                "zoom_smoothing": 0.12,
                # Own-camera visual servo (core/ptz_tracker.py): each CamBot
                # aims from ITS OWN ball detection only (never the noisy overhead
                # track). visual_gain_deg = aim-target degrees per unit of
                # normalised image offset; visual_max_step_deg caps that per
                # tick; search_home_after_s = idle time before easing home.
                "visual_gain_deg": 6.0,
                "visual_max_step_deg": 6.0,
                "search_home_after_s": 2.0,
                # Global on/off for autonomous CamBot tracking, toggled live
                # from the sidebar -- independent of a CamBot's manual-control
                # override (GUI's CamBot Test tab). Off = both rigs hold their
                # current position instead of aiming at the ball.
                "tracking_enabled": True,
            },

            # Robots identified by their ArUco marker id. 8 "sesame" robots
            # across 4 teams: orange(1,2), blue(3,4), red(5,6), green(7,8).
            "robots": [
                {"marker_id": 1, "name": "Orange 1", "team": "orange", "color": "#f57c00"},
                {"marker_id": 2, "name": "Orange 2", "team": "orange", "color": "#ffb74d"},
                {"marker_id": 3, "name": "Blue 1", "team": "blue", "color": "#1e88e5"},
                {"marker_id": 4, "name": "Blue 2", "team": "blue", "color": "#42a5f5"},
                {"marker_id": 5, "name": "Red 1", "team": "red", "color": "#e53935"},
                {"marker_id": 6, "name": "Red 2", "team": "red", "color": "#ef5350"},
                {"marker_id": 7, "name": "Green 1", "team": "green", "color": "#43a047"},
                {"marker_id": 8, "name": "Green 2", "team": "green", "color": "#81c784"},
            ],

            # Matches are always 2v2. Only these 2 of the 4 teams' robots are
            # on the field right now -- the other team is off charging. Purely
            # a roster/display concept: swap it from the Robots tab between
            # matches. Robots on a benched team are ignored as camera-tracking
            # fallback targets and excluded from the live field view even if
            # a marker is still in camera view.
            # win_target = the "first to N" a Start Game uses (0 = endless /
            # scoreboard only, set live from the GUI's game format selector).
            "match": {
                "teams": ["orange", "blue"],
                "win_target": 0,
            },

            # Broadcast display identity for each team key -- separate from
            # the individual robots' colors (which vary per-robot so robots
            # on the same team are distinguishable on the field view). This
            # is what the scoreboard overlay (gui/overlay/) shows: a solid
            # team color + a short abbreviation, editable from the GUI's
            # Overlay tab without touching individual robots.
            "teams": {
                "orange": {"display": "Orange", "abbr": "ORA", "color": "#f57c00"},
                "blue": {"display": "Blue", "abbr": "BLU", "color": "#1e88e5"},
                "red": {"display": "Red", "abbr": "RED", "color": "#e53935"},
                "green": {"display": "Green", "abbr": "GRN", "color": "#43a047"},
            },

            # Local HTTP server for the broadcast web element (gui/overlay/).
            # Webcams stream into Auto Producer, which composites the active
            # camera + scoreboard + effects and streams the finished picture
            # as MJPEG. Add ONE OBS Browser Source (or a fullscreen browser)
            # pointed at http://<host>:<port>/program.html -- no per-camera
            # scenes to manage. /scoreboard.html still serves the transparent
            # scoreboard bar alone for layering over a separate feed. Both
            # poll /api/state themselves; the server just needs to be reachable
            # from wherever OBS runs (127.0.0.1 if it's the same machine).
            # program_* control the composited feed streamed at /program.mjpg.
            "overlay": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": 8899,
                "program_width": 1280,
                "program_height": 720,
                "program_fps": 25,
                "program_quality": 80,
            },

            # Autonomous director behaviour.
            "director": {
                "enabled": True,
                "min_dwell_s": 1.5,          # min time on a camera before switching
                "max_shot_s": 5.0,           # hold one side cam this long, then cut
                "goal_celebration_s": 2.5,   # dwell on top-down wide after a goal
                "idle_timeout_s": 8.0,       # no action -> top-down wide
                "center_deadband_cm": 15,    # hysteresis around midfield for L/R side
                "ball_near_goal_cm": 30,     # ball within this of a goal drives zoom
                "kick_speed_cmps": 60,       # ball speed above this = a kick
                "countdown_s": 3,            # on-screen countdown before a game goes live
            },

            # Data-driven condition -> action rules for effects and sounds.
            "conditions": [
                {
                    "name": "Goal Horn (Left)",
                    "event": "goal_scored",
                    "params": {"side": "left"},
                    "actions": [{"type": "play_media", "source": "Goal Horn"}],
                    "cooldown_s": 5.0,
                    "enabled": True,
                },
                {
                    "name": "Goal Horn (Right)",
                    "event": "goal_scored",
                    "params": {"side": "right"},
                    "actions": [{"type": "play_media", "source": "Goal Horn"}],
                    "cooldown_s": 5.0,
                    "enabled": True,
                },
                {
                    "name": "Kick SFX",
                    "event": "kick",
                    "params": {},
                    "actions": [{"type": "play_media", "source": "Kick SFX"}],
                    "cooldown_s": 0.4,
                    "enabled": True,
                },
            ],
        }
