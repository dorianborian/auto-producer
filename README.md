<img width="80%" height="auto" alt="autoproducer-github-banner" src="https://github.com/user-attachments/assets/314e3815-6284-4e20-b68c-b04c10f3b0e9" />

---

Autonomous live-production toolset for OBS. (also works isolated from OBS) It ingests camera inputs, *understands*
what's happening on a mini-soccer field, and directs the broadcast — switching
cameras, physically panning/tilting two robot-tracking cameras, zooming into the
action, and firing effects/sounds — with no human operator.

Everything runs in **simulation mode** out of the box, so you can develop and
demo the whole system with zero hardware attached. The multiview even renders
synthetic 3D camera feeds so you can watch the tracking behave.

## Quick start

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
pip install -r requirements.txt
python main.py
```

The engine starts automatically in simulation. The **Multiview** tab shows all
three camera feeds live, with a red border on whichever one is the current
program (on-air) camera.

## The field

- Playable area: **2 ft x 4 ft** (60.96 cm x 121.92 cm), origin at field centre.
- Goals: **29.2 cm** wide, one at each end of the long axis.
- 8 "sesame" robots on the field, identified by ArUco marker id and split into 4
  teams:

  | Marker IDs | Team   |
  |-----------|--------|
  | 1, 2      | Orange |
  | 3, 4      | Blue   |
  | 5, 6      | Red    |
  | 7, 8      | Green  |

- 4 fixed corner markers, ids **20-23**, at known field positions — used only to
  build the pixel→field homography for the overhead camera (see `vision.field_corners`
  in `config.json`).

Matches are always **2v2**: only 2 of the 4 teams are on the field at a time, the
other team's robots are off charging. Pick the active pair (and swap in the charged
team) from the **Robots** tab's "Current Match" section — the benched teams' robots
are then ignored as camera-tracking fallback targets and hidden from the live field
view, even if a marker is still visible to the overhead camera.

## The camera rig

| Camera        | Type       | Role                                                     |
|---------------|------------|----------------------------------------------------------|
| **Top-Down**  | stationary | Slight-angle overhead. Also the ArUco/ball vision source and the wide/replay shot. |
| **CamBot1**   | pan-tilt   | Behind one goal, follows the ball.                       |
| **CamBot2**   | pan-tilt   | Behind the other goal, follows the ball.                 |

Both CamBots track the ball continuously: the overhead camera drives an open-loop
aim (each rig computes servo angles from its own field position and the ball's
field coordinates), and each CamBot also runs its **own OpenCV ball tracking**
on its live feed, which trims the aim closed-loop and is cross-referenced against
the overhead camera's ball position to verify it's actually on target (surfaced
as a ✓/○ marker on the Dashboard and a crosshair overlay in the Multiview). The
director then puts whichever CamBot has the **best angle** on air, falling back
to the top-down wide shot for replays and idle moments.

## Hardware

A single **ESP32-S3** over USB serial drives a **PCA9685** servo driver (I²C,
default SDA/SCL) moving the 4 servos (2 per CamBot) — it's servo-out only, no
sensor input. The host sends `S0:1500;1:1500;2:1450;3:1600` lines (channel:pulse
in microseconds). **1500 µs = dead-centre**: 0° pan (level), 90° tilt (the
CamBots are mounted so their tilt servo's home pulse points the camera
straight down at the field).

Channel map: `ch0 = CamBot1 pan, ch1 = CamBot1 tilt, ch2 = CamBot2 pan,
ch3 = CamBot2 tilt`.

Reference firmware is in [`firmware/esp32_auto_producer/`](firmware/esp32_auto_producer/).
The host side of this protocol lives in `modules/esp32_link.py`.

There are no ultrasonic goal sensors — they couldn't tell a ball in the goal
mouth from a robot parked there. Goal detection instead comes entirely from the
overhead camera: it watches the ball's position and trajectory to tell when a
shot is heading at a goal and when it actually crosses the line
(`core/world_state.py: update_goals`).

## Architecture

```
main.py            Boots config + engine (background thread) + GUI (main thread)
core/
  engine.py        Real-time loop: gather inputs -> update world -> direct -> effects
  world_state.py   Thread-safe truth: robots, ball, goals, score, per-camera state
  director.py      Best-angle camera selection (priority + dwell/hysteresis)
  ptz_tracker.py   CameraTracker: aims both CamBots, eases servos + zoom, applies
                   visual-servo trim from each CamBot's own ball detection
  event_system.py  Data-driven condition -> action rules (media, filters, scenes)
modules/
  obs_integration.py  OBS WebSocket v5 control incl. virtual-zoom crop transforms
  esp32_link.py       Serial link to the ESP32: PCA9685 servo pulses out (us)
  vision_tracker.py   ArUco robot tracking + ball tracking on the overhead cam
  cambot_vision.py    Each CamBot's own OpenCV ball tracking + overhead cross-check
  ball_detect.py      Shared ball detector: YOLO (default) or HSV colour +
                       roundness fallback
  feed_renderer.py    Synthetic 3D camera views (sim) / real capture (live)
  simulator.py        Shared physics-lite match sim feeding vision + cambot vision
utils/
  config.py        JSON config with schema back-fill + per-module sim overrides
gui/
  app.py           customtkinter multiview + dashboard + full configuration tabs
tools/
  test_cambot.py      Bring-up test: one CamBot's ball tracking + servo control
  list_cameras.py     Shows every detected camera's live feed labeled by index
  identify_camera.py  Live-verified assignment of a camera to a role
                       (cambot1/cambot2/topdown)
```

### How it directs

Each tick (~30 Hz) the engine folds vision data into the `WorldState` (detecting
kicks from the overhead camera, and goals/approach events from the ball's
position and trajectory relative to the goals). The **Director** picks a camera
by priority, with a minimum dwell time so it cuts cleanly instead of flickering:

| Priority | State    | Trigger                              | Camera        |
|----------|----------|---------------------------------------|---------------|
| 3        | replay   | just after a goal (celebration)      | Top-Down wide |
| 1        | tracking | normal play                          | best-angle CamBot |
| 0        | idle     | no action for `idle_timeout_s`       | Top-Down wide |

The **CameraTracker** aims both CamBots at the ball (or the robot closest to the
ball when the ball is lost), easing the servo angles smoothly and trimming from
each CamBot's own ball detection, and "breathes" a digital zoom that punches in
near the goals and pulls back for fast midfield play — applied to the live
camera in OBS via crop transforms.

The **event system** matches game events (`goal_scored`, `kick`, `ball_near_goal`,
…) to configurable actions (play media, toggle filters, override scenes) with
per-condition cooldowns. Edit these on the **Conditions** tab.

## Going live (real hardware)

Uncheck **Simulation Mode** (or set per-module overrides on the OBS / ESP32 /
Vision tabs to `Off`), then **Apply & Restart**. If a real backend fails to
initialise it automatically falls back to simulation and logs why, so a missing
camera or COM port never crashes the show.

- **OBS**: enable the WebSocket server (Tools → WebSocket Server Settings, v5,
  port 4455) and set the password on the OBS tab. On the **Cameras** tab, map
  each camera to its OBS scene name and set the capture index for its feed.
  Run `tools/identify_camera.py` to assign indices by watching each camera's
  live feed and confirming which physical device it is (stop the main app
  first -- it opens its own handles on every index it finds and will fight
  anything else that already has a camera open); `tools/list_cameras.py`
  shows the same live-labeled-by-index view without writing to config, if
  you just want to look. There's no reliable way to predict which numeric
  index a camera will get ahead of time -- especially with two identical
  camera models (same Windows device name, e.g. two Logitech C270s) or any
  virtual-camera software installed (phone-cam apps, OBS Virtual Cam, etc.
  all register their own capture devices) -- so both tools verify live
  rather than guess. Indices can drift after a reboot or reconnecting
  hardware; just re-run `tools/identify_camera.py` if a feed ever looks
  wrong, it takes under a minute.
- **ESP32**: set the serial port on the **ESP32** tab; flash the firmware in
  `firmware/`. Tune the servo channels, centre pulse (µs), µs-per-degree, and
  gains per CamBot on the **Cameras** tab so each rig points where you expect —
  1500 µs should be dead-centre on your actual servos (0° pan / 90° tilt,
  pointing straight down); adjust `pan_us_per_deg`/`tilt_us_per_deg` to match
  their datasheet if 1000-2000 µs isn't their real ±90° range. Use
  `tools/test_cambot.py` to verify tracking and servo direction before a full
  system test.
- **Vision**: place ArUco markers on the robots (ids matching the **Robots**
  tab) in view of the top-down camera. For accurate field coordinates, add four
  reference markers at known field positions under `vision.field_corners` in
  `config.json` to build the pixel→field homography; without it the tracker
  falls back to scaled image coordinates.
- **Ball**: detected with a YOLO object detector by default
  (`vision.ball.detector: "yolo"`) -- it recognises the ball by learned
  shape/texture rather than a hand-tuned colour range, which is far more
  reliable for a plain white ball (colour thresholding has to fight the fact
  that white has essentially no hue and any pale/bright thing in frame --
  glare, a field line -- can pass a colour filter). Run
  `pip install -r requirements.txt` to pull in `ultralytics`; it downloads
  the small COCO-pretrained `yolov8n.pt` model on first use and detects its
  "sports ball" class. Point `vision.ball.yolo_model` at a custom-trained
  `.pt` file if you fine-tune a model on your own ball for better accuracy.
  If `ultralytics` isn't installed (or fails to load), the system
  automatically and silently falls back to the HSV colour + roundness
  detector (`vision.ball.hsv_lower/upper`, tuned for a white/grey ball out
  of the box: full hue range, low saturation, high value; `min_circularity`
  rejects other bright/pale things that aren't actually round). Force that
  path with `vision.ball.detector: "hsv"`.
  In `tools/test_cambot.py`, press `y` to toggle live between YOLO and HSV
  detection for comparison, `b` to apply the white-ball HSV preset, and drag
  "Min Round x100" to 0 first (in HSV mode) if you need to check whether the
  colour mask is picking up anything at all before tuning shape.

All tunables (field size, camera placement, dwell times, zoom range, kick
sensitivity) live in `config.json` and are editable from the GUI.
