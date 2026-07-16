import time
import math
import threading
from collections import deque
from dataclasses import dataclass, field, asdict


@dataclass
class Robot:
    marker_id: int
    name: str = ""
    team: str = ""
    color: str = "#ffffff"
    x: float = 0.0            # field coords, cm
    y: float = 0.0
    heading: float = 0.0      # degrees
    last_seen: float = 0.0    # monotonic timestamp
    visible: bool = False


@dataclass
class Ball:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0           # cm/s
    vy: float = 0.0
    speed: float = 0.0        # cm/s magnitude
    last_seen: float = 0.0
    visible: bool = False


@dataclass
class Goal:
    ball_inside: bool = False   # ball currently within the goal mouth (vision)
    approaching: bool = False   # ball heading toward this goal


@dataclass
class GameEvent:
    type: str                 # "goal_scored", "kick", "ball_near_goal", ...
    t: float                  # monotonic timestamp
    params: dict = field(default_factory=dict)


class WorldState:
    """Thread-safe snapshot of everything the producer knows about the game.

    The engine thread mutates this each tick; the GUI reads snapshots. All
    coordinates are field centimetres with the origin at the field centre.
    """

    def __init__(self, config):
        self._lock = threading.RLock()
        self.config = config

        # The 2 teams playing the current 2v2 match; the other team's robots
        # are benched/charging (see 'match' in config).
        self.match_teams = list(config.get("match.teams", []))

        # Build robots from config, keyed by marker id.
        self.robots = {}
        for r in config.get("robots", []):
            self.robots[r["marker_id"]] = Robot(
                marker_id=r["marker_id"],
                name=r.get("name", f"Robot {r['marker_id']}"),
                team=r.get("team", ""),
                color=r.get("color", "#ffffff"),
            )

        self.ball = Ball()
        self.goals = {"left": Goal(), "right": Goal()}
        self.score = {"left": 0, "right": 0}
        self.match_elapsed_s = 0.0   # counts up only while game_state == "live"
                                      # (core/engine.py's tick loop advances
                                      # this) -- the scoreboard overlay's clock

        # Game/round controller. A "game" is a first-to-N series started from
        # the GUI: it runs a countdown, then goes live, then ends when a side
        # reaches win_target. game_state drives the overlay's countdown /
        # winner graphics and gates scoring + the match clock.
        self.win_target = int(config.get("match.win_target", 0))  # 0 = endless
        self.game_state = "idle"     # idle | countdown | live | final
        self.countdown_end = 0.0     # monotonic deadline while counting down
        self.countdown_total = 0     # the full countdown length (for the ring)
        self.winner_side = None      # "left"/"right" once game_state == "final"

        self.events = deque(maxlen=200)
        self.active_scene = None
        self.active_camera = None
        self.director_state = "idle"
        self.tracking_label = "-"

        # Per-camera live state (physical pan/tilt + virtual zoom framing).
        # tilt defaults to 90 (camera pointing down, 1500us) to match the ptz
        # tracker's tilt-centre convention; overwritten on the first tick.
        self.cameras = {}
        for key in config.get("cameras", {}):
            self.cameras[key] = {
                "pan": 0.0, "tilt": 90.0, "zoom": 1.0,
                "cx": 0.5, "cy": 0.5,     # normalised framing centre for render
                "active": False, "dist": 0.0,
                "ball_detected": False, "verified": False,
            }

        self.tick = 0
        self.fps = 0.0
        self.last_action_t = time.monotonic()   # last time meaningful play happened
        self.running = False

    # --------------------------------------------------------------- context
    def lock(self):
        return self._lock

    # ------------------------------------------------------------ goal geometry
    def goal_zone_cm(self, side):
        """The rectangle (x_min, x_max, y_min, y_max) in field cm that counts
        as a goal for `side`. This is the single source of truth for goal
        detection AND for the faint zone drawn on the top-down view, so what
        you see is exactly what scores. Depth extends behind the goal line."""
        g = self.config.get(f"field.goal_{side}", {})
        gx = g.get("x", 0.0)
        gy = g.get("y", 0.0)
        gw = g.get("width_cm", 30.0)
        depth = g.get("depth_cm", 25.0)
        half = gw / 2.0
        if side == "left":
            return (gx - depth, gx, gy - half, gy + half)
        return (gx, gx + depth, gy - half, gy + half)

    # ---------------------------------------------------------------- updates
    def update_goals(self, near_goal_cm):
        """Vision-based goal detection from the overhead camera's ball track.

        A goal is scored when the ball enters a goal's detection zone
        (goal_zone_cm -- the same rectangle drawn on the top-down view); a
        `ball_near_goal` event fires when the ball is heading toward a goal and
        closing on it. Scoring is suppressed during a countdown or after a game
        is decided (game_state in countdown/final). Returns generated events.
        """
        generated = []
        with self._lock:
            if not self.ball.visible:
                return generated
            now = time.monotonic()
            scoring_open = self.game_state not in ("countdown", "final")
            for side in ("left", "right"):
                g = self.config.get(f"field.goal_{side}", {})
                gx, gy = g.get("x", 0), g.get("y", 0)
                goal = self.goals[side]

                x_min, x_max, y_min, y_max = self.goal_zone_cm(side)
                inside = (x_min <= self.ball.x <= x_max
                          and y_min <= self.ball.y <= y_max)
                if inside and not goal.ball_inside and scoring_open:
                    self.score[side] += 1
                    self.last_action_t = now
                    ev = GameEvent(type="goal_scored", t=now,
                                   params={"side": side, "score": self.score[side]})
                    self.events.append(ev)
                    generated.append(ev)
                    generated += self._check_win(side, now)
                goal.ball_inside = inside

                heading_toward = self.ball.vx < 0 if side == "left" else self.ball.vx > 0
                dist = math.hypot(self.ball.x - gx, self.ball.y - gy)
                approaching = heading_toward and dist < near_goal_cm and self.ball.speed > 20
                if approaching and not goal.approaching:
                    ev = GameEvent(type="ball_near_goal", t=now, params={"side": side})
                    self.events.append(ev)
                    generated.append(ev)
                goal.approaching = approaching
        return generated

    def _check_win(self, side, now):
        """If `side` just reached the win target during a live game, end the
        game and emit a game_won event. Caller must hold the lock."""
        if (self.win_target and self.game_state == "live"
                and self.score[side] >= self.win_target):
            self.game_state = "final"
            self.winner_side = side
            ev = GameEvent(type="game_won", t=now,
                           params={"side": side, "score": self.score[side]})
            self.events.append(ev)
            return [ev]
        return []

    # ------------------------------------------------------------ game control
    def start_game(self, win_target, countdown_s=3):
        """Begin a fresh first-to-N game: zero the score/clock, run a
        countdown, then go live (see update_game). Emits countdown_start so the
        overlay can kick off its on-screen countdown + sound."""
        with self._lock:
            self.score = {"left": 0, "right": 0}
            self.match_elapsed_s = 0.0
            self.goals = {"left": Goal(), "right": Goal()}
            self.events.clear()
            self.win_target = int(win_target)
            self.winner_side = None
            self.countdown_total = int(countdown_s)
            self.countdown_end = time.monotonic() + countdown_s
            self.game_state = "countdown"
            self.last_action_t = time.monotonic()
            ev = GameEvent(type="countdown_start", t=time.monotonic(),
                           params={"seconds": int(countdown_s),
                                   "win_target": int(win_target)})
            self.events.append(ev)

    def stop_game(self):
        """Abort the current game/countdown back to idle (score kept)."""
        with self._lock:
            self.game_state = "idle"
            self.countdown_end = 0.0
            self.winner_side = None

    def update_game(self):
        """Advance the countdown->live transition. Call once per tick. Returns
        generated events (game_start when the countdown elapses)."""
        generated = []
        with self._lock:
            if self.game_state == "countdown" and time.monotonic() >= self.countdown_end:
                self.game_state = "live"
                self.last_action_t = time.monotonic()
                ev = GameEvent(type="game_start", t=time.monotonic(), params={})
                self.events.append(ev)
                generated.append(ev)
        return generated

    def update_vision(self, vision_data, kick_speed_cmps):
        """Apply a vision payload (robots + ball). Returns generated events."""
        generated = []
        with self._lock:
            now = time.monotonic()

            robots = vision_data.get("robots", {})
            for mid, robot in self.robots.items():
                data = robots.get(mid) or robots.get(str(mid))
                if data:
                    robot.x = data.get("x", robot.x)
                    robot.y = data.get("y", robot.y)
                    robot.heading = data.get("heading", robot.heading)
                    robot.last_seen = now
                    robot.visible = True
                elif now - robot.last_seen > 1.0:
                    robot.visible = False

            ball_data = vision_data.get("ball")
            if ball_data:
                prev_x, prev_y, prev_t = self.ball.x, self.ball.y, self.ball.last_seen
                self.ball.x = ball_data.get("x", self.ball.x)
                self.ball.y = ball_data.get("y", self.ball.y)
                dt = now - prev_t if prev_t else 0
                if 0 < dt < 1.0:
                    self.ball.vx = (self.ball.x - prev_x) / dt
                    self.ball.vy = (self.ball.y - prev_y) / dt
                    new_speed = math.hypot(self.ball.vx, self.ball.vy)
                    # Kick = a sharp jump in ball speed.
                    if new_speed > kick_speed_cmps and self.ball.speed <= kick_speed_cmps:
                        ev = GameEvent(type="kick", t=now,
                                       params={"speed": round(new_speed, 1)})
                        self.events.append(ev)
                        generated.append(ev)
                    self.ball.speed = new_speed
                    if new_speed > 20:
                        self.last_action_t = now
                self.ball.last_seen = now
                self.ball.visible = True
            elif now - self.ball.last_seen > 1.0:
                self.ball.visible = False

        return generated

    def add_event(self, event_type, **params):
        with self._lock:
            ev = GameEvent(type=event_type, t=time.monotonic(), params=params)
            self.events.append(ev)
            return ev

    def reset_match(self):
        """Zero the score and match clock for a fresh match, without
        touching camera/tracking state -- used by the GUI's Overlay tab
        before a new match starts."""
        with self._lock:
            self.score = {"left": 0, "right": 0}
            self.match_elapsed_s = 0.0
            self.goals = {"left": Goal(), "right": Goal()}
            self.events.clear()
            self.game_state = "idle"
            self.winner_side = None
            self.countdown_end = 0.0

    # --------------------------------------------------------------- queries
    def closest_robot_to(self, x, y, visible_only=True, active_only=True):
        """Return the Robot nearest to (x, y), or None.

        active_only excludes robots on a benched (non-match) team, so a
        charging robot that's still visible on the sideline never becomes a
        camera-tracking fallback target.
        """
        with self._lock:
            best, best_d = None, float("inf")
            for robot in self.robots.values():
                if visible_only and not robot.visible:
                    continue
                if active_only and self.match_teams and robot.team not in self.match_teams:
                    continue
                d = math.hypot(robot.x - x, robot.y - y)
                if d < best_d:
                    best, best_d = robot, d
            return best

    def action_point(self):
        """The point the producer cares about right now.

        Prefers the ball; falls back to the robot closest to the ball's last
        known position; finally the field centre.
        """
        with self._lock:
            if self.ball.visible:
                return (self.ball.x, self.ball.y)
            robot = self.closest_robot_to(self.ball.x, self.ball.y)
            if robot:
                return (robot.x, robot.y)
            return (0.0, 0.0)

    def seconds_since_action(self):
        with self._lock:
            return time.monotonic() - self.last_action_t

    def recent_events(self, n=20):
        with self._lock:
            return list(self.events)[-n:]

    # -------------------------------------------------------------- snapshot
    def snapshot(self):
        """Return a plain-dict copy safe to read from the GUI thread."""
        with self._lock:
            return {
                "robots": {mid: asdict(r) for mid, r in self.robots.items()},
                "ball": asdict(self.ball),
                "goals": {s: asdict(g) for s, g in self.goals.items()},
                "score": dict(self.score),
                "match_elapsed_s": round(self.match_elapsed_s, 1),
                "match_teams": list(self.match_teams),
                "game_state": self.game_state,
                "win_target": self.win_target,
                "winner_side": self.winner_side,
                "countdown_total": self.countdown_total,
                "countdown_remaining": (round(max(0.0, self.countdown_end - time.monotonic()), 2)
                                        if self.game_state == "countdown" else 0.0),
                "active_scene": self.active_scene,
                "active_camera": self.active_camera,
                "director_state": self.director_state,
                "tracking_label": self.tracking_label,
                "cameras": {k: dict(v) for k, v in self.cameras.items()},
                "tick": self.tick,
                "fps": round(self.fps, 1),
                "running": self.running,
                "seconds_since_action": round(self.seconds_since_action(), 1),
                "events": [asdict(e) for e in self.recent_events(12)],
            }
