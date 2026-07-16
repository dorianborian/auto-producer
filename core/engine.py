import time
import threading

from core.world_state import WorldState
from core.event_system import EventSystem
from core.director import Director
from core.ptz_tracker import CameraTracker
from modules.obs_integration import OBSController
from modules.vision_tracker import VisionTracker
from modules.cambot_vision import CamBotVision
from modules.esp32_link import ESP32Link
from modules.simulator import MatchSimulator
from modules.feed_renderer import FeedRenderer
from modules.overlay_server import OverlayServer


class ProducerEngine:
    """Owns the real-time production loop.

    Each tick it gathers sensor + vision inputs into the shared WorldState,
    lets the Director choose a camera, drives both pan-tilt rigs toward the
    ball, and fires condition-based effects. Runs on its own thread so the GUI
    stays responsive.
    """

    TICK_HZ = 30

    def __init__(self, config):
        self.config = config
        self.world = WorldState(config)
        self.event_system = EventSystem(config)
        self.director = Director(config, self.world)

        self._thread = None
        self._running = False
        self._paused = False
        self._lock = threading.Lock()

        self._build_modules()

    # --------------------------------------------------------------- assembly
    def _build_modules(self):
        # A shared simulator keeps simulated sensors and vision consistent.
        need_sim = self.config.simulate("esp32") or self.config.simulate("vision")
        self.simulator = MatchSimulator(self.config) if need_sim else None

        self.obs = OBSController(self.config)
        self.link = ESP32Link(self.config, self.simulator)
        self.vision = VisionTracker(self.config, self.simulator)
        self.cambot_vision = {
            key: CamBotVision(self.config, key, self.world, self.simulator)
            for key, cfg in self.config.get("cameras", {}).items()
            if cfg.get("type") == "ptz"
        }
        self.tracker = CameraTracker(self.config, self.obs, self.world, self.link,
                                     self.cambot_vision)
        self.feed_renderer = FeedRenderer(self.config, self.world, self.simulator,
                                          self.cambot_vision, self.vision)
        self.overlay = OverlayServer(self.config, self.world, is_paused=self.is_paused,
                                     feed_renderer=self.feed_renderer)

    # -------------------------------------------------------------- lifecycle
    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()

    def run(self):
        self.obs.connect()
        self.link.connect()
        self.vision.start()
        for cam in self.cambot_vision.values():
            cam.start()
        self.tracker.start()
        self.overlay.start()

        # Seed a sensible starting program (top-down wide).
        if self.director.wide_key:
            self.world.active_camera = self.director.wide_key
            self.world.active_scene = self.config.get(
                f"cameras.{self.director.wide_key}.scene")
            self.director.current_camera = self.director.wide_key

        self.world.running = True
        print("[Engine] Running. Listening for events...")

        tick_dt = 1.0 / self.TICK_HZ
        last = time.monotonic()
        while self._running:
            loop_start = time.monotonic()
            if not self._paused:
                self._tick()
                # Fixed per-tick increment (not measured wall-clock dt) so the
                # scoreboard clock can't jump forward by a paused duration --
                # see WorldState.match_elapsed_s. Only advances once a started
                # game goes live (after its countdown), so the clock reads 0
                # through the countdown and freezes on the final whistle.
                if self.world.game_state == "live":
                    self.world.match_elapsed_s += tick_dt

            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                self.world.fps = 0.9 * self.world.fps + 0.1 * (1.0 / dt)

            elapsed = time.monotonic() - loop_start
            time.sleep(max(0.0, tick_dt - elapsed))

        self.world.running = False

    def _tick(self):
        with self._lock:
            if self.simulator is not None:
                self.simulator.update()

            # 1. Gather inputs.
            vision_data = self.vision.get_tracking_data()

            # 2. Fold into the world state (also detects kicks and, from the
            # updated ball position, goals). update_game advances a running
            # countdown into live play.
            events = []
            events += self.world.update_game()
            events += self.world.update_vision(
                vision_data, self.config.get("director.kick_speed_cmps", 120))
            events += self.world.update_goals(
                self.config.get("director.ball_near_goal_cm", 30))

            # 3. Autonomous camera direction (returns a camera key).
            cam_key = self.director.decide(events)
            if cam_key:
                self.world.active_camera = cam_key
                scene = self.config.get(f"cameras.{cam_key}.scene")
                self.world.active_scene = scene
                self.obs.switch_scene(scene)

            # 4. Drive both pan-tilt cameras + the active camera's zoom.
            self.tracker.update(self.world.active_camera)

            # 5. Condition-driven effects and sounds.
            self.event_system.evaluate(events, self.world, self.obs)

            self.world.tick += 1

    # ----------------------------------------------------------------- control
    def start_game(self, win_target):
        """Kick off a first-to-`win_target` game with an on-screen countdown
        (length from director.countdown_s). Also makes sure the engine loop is
        running so the countdown actually advances."""
        if not self._running:
            self.start()
        countdown_s = self.config.get("director.countdown_s", 3)
        self._paused = False
        self.world.start_game(win_target, countdown_s)

    def stop_game(self):
        self.world.stop_game()

    def pause(self, paused=True):
        self._paused = paused

    def is_paused(self):
        return self._paused

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self.obs.disconnect()
        self.link.disconnect()
        self.vision.stop()
        for cam in self.cambot_vision.values():
            cam.stop()
        self.tracker.stop()
        self.feed_renderer.release()
        self.overlay.stop()
        print("[Engine] Stopped.")

    def apply_config(self):
        """Re-read live tunables (director thresholds, conditions) in place."""
        self.director.reload()
        self.event_system.reload()
        self.world.match_teams = list(self.config.get("match.teams", []))

    def restart(self):
        """Full teardown + rebuild, needed after connection/sim/camera changes."""
        was_running = self._running
        if was_running:
            self.stop()
        self.world = WorldState(self.config)
        self.director = Director(self.config, self.world)
        self.event_system = EventSystem(self.config)
        self._build_modules()
        if was_running:
            self.start()
