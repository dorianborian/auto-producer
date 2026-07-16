import time
import math
import random


class MatchSimulator:
    """A lightweight physics-lite simulation of a mini-soccer match.

    The overhead vision tracker and each CamBot's vision both read from this
    single shared instance in simulation mode so every camera agrees about
    where the ball and robots are.

    All speeds scale with the field length so the motion looks natural at any
    field size. Coordinates are field centimetres, origin at the field centre.
    """

    def __init__(self, config):
        self.config = config
        field = config.get("field", {})
        self.L = field.get("length_cm", 300)
        self.W = field.get("width_cm", 200)
        self.goal_w = field.get("goal_left", {}).get("width_cm", 60)

        self.half_L = self.L / 2
        self.half_W = self.W / 2

        # Scale motion relative to the original 300 cm design field.
        self.scale = self.L / 300.0
        self.kick_dist = max(4.0, 0.05 * self.L)
        self.min_speed = 15 * self.scale
        # Only a genuine hard shot scores; anything slower bounces off the
        # goal line. Keeps demo goals occasional so the side cameras dominate.
        self.shot_speed = 125 * self.scale

        # Ball state.
        self.ball_x = 0.0
        self.ball_y = 0.0
        self.ball_vx = random.uniform(-80, 80) * self.scale
        self.ball_vy = random.uniform(-60, 60) * self.scale

        # Robots chase the ball. Seed positions across the field.
        self.robots = {}
        for r in config.get("robots", []):
            mid = r["marker_id"]
            self.robots[mid] = {
                "x": random.uniform(-self.half_L * 0.6, self.half_L * 0.6),
                "y": random.uniform(-self.half_W * 0.6, self.half_W * 0.6),
                "heading": random.uniform(0, 360),
                "speed": random.uniform(60, 95) * self.scale,
                # Personal approach offset so they surround the ball instead of
                # stacking and instantly funnelling it into a goal.
                "offset": (random.uniform(-8, 8) * self.scale,
                           random.uniform(-8, 8) * self.scale),
                "last_kick": 0.0,
            }

        self._last_t = time.monotonic()
        self._goal_freeze_until = 0.0
        self._pending_kickoff = (60 * self.scale, 40 * self.scale)

    # ------------------------------------------------------------------ step
    def update(self):
        now = time.monotonic()
        dt = min(now - self._last_t, 0.1)
        self._last_t = now
        if dt <= 0:
            return

        if now < self._goal_freeze_until:
            self.ball_x = self.ball_y = 0.0
            self.ball_vx = self.ball_vy = 0.0
            self._move_robots(dt)
            return

        self.ball_x += self.ball_vx * dt
        self.ball_y += self.ball_vy * dt
        self.ball_vx *= 0.99
        self.ball_vy *= 0.99

        # Keep a little life in the ball so play never fully stops.
        if math.hypot(self.ball_vx, self.ball_vy) < self.min_speed:
            self.ball_vx += random.uniform(-25, 25) * self.scale
            self.ball_vy += random.uniform(-25, 25) * self.scale

        self._handle_walls_and_goals(now)
        self._move_robots(dt)

    # ---------------------------------------------------------------- physics
    def _handle_walls_and_goals(self, now):
        in_goal_mouth = abs(self.ball_y) < self.goal_w / 2

        if self.ball_x < -self.half_L:
            if in_goal_mouth and abs(self.ball_vx) > self.shot_speed:
                self._score_and_reset(now)
                return
            self.ball_x = -self.half_L
            self.ball_vx = abs(self.ball_vx)
        elif self.ball_x > self.half_L:
            if in_goal_mouth and abs(self.ball_vx) > self.shot_speed:
                self._score_and_reset(now)
                return
            self.ball_x = self.half_L
            self.ball_vx = -abs(self.ball_vx)

        if self.ball_y < -self.half_W:
            self.ball_y = -self.half_W
            self.ball_vy = abs(self.ball_vy)
        elif self.ball_y > self.half_W:
            self.ball_y = self.half_W
            self.ball_vy = -abs(self.ball_vy)

    def _score_and_reset(self, now):
        self.ball_x = math.copysign(self.half_L + 3, self.ball_x)
        self.ball_vx = self.ball_vy = 0.0
        self._goal_freeze_until = now + 2.5
        self._pending_kickoff = (random.uniform(-90, 90) * self.scale,
                                 random.uniform(-70, 70) * self.scale)

    def _move_robots(self, dt):
        now = time.monotonic()
        if self._goal_freeze_until and now >= self._goal_freeze_until:
            self.ball_x = self.ball_y = 0.0
            self.ball_vx, self.ball_vy = self._pending_kickoff
            self._goal_freeze_until = 0.0

        for mid, rob in self.robots.items():
            ox, oy = rob["offset"]
            dx = (self.ball_x + ox) - rob["x"]
            dy = (self.ball_y + oy) - rob["y"]
            dist = math.hypot(dx, dy) or 1.0
            step = rob["speed"] * dt
            rob["x"] += (dx / dist) * step
            rob["y"] += (dy / dist) * step
            rob["heading"] = math.degrees(math.atan2(dy, dx)) % 360

            rob["x"] = max(-self.half_L, min(self.half_L, rob["x"]))
            rob["y"] = max(-self.half_W, min(self.half_W, rob["y"]))

            # Softer, less frequent kicks with more lateral spread -> longer
            # rallies and fewer runaway goals.
            bdist = math.hypot(self.ball_x - rob["x"], self.ball_y - rob["y"])
            if (bdist < self.kick_dist and now >= self._goal_freeze_until
                    and now - rob["last_kick"] > 0.85):
                rob["last_kick"] = now
                kdx = self.ball_x - rob["x"]
                kdy = self.ball_y - rob["y"]
                kdist = math.hypot(kdx, kdy) or 1.0
                kick = random.uniform(55, 105) * self.scale
                # Bias the kick toward midfield so play doesn't beeline into a
                # goal every touch -> longer rallies, occasional goals.
                center_bias = -0.35 * (self.ball_x / self.half_L)
                self.ball_vx = ((kdx / kdist + center_bias) * kick
                                + random.uniform(-55, 55) * self.scale)
                self.ball_vy = (kdy / kdist) * kick + random.uniform(-60, 60) * self.scale

    # ------------------------------------------------------------- payloads
    def vision_payload(self):
        robots = {
            mid: {"x": round(r["x"], 1), "y": round(r["y"], 1),
                  "heading": round(r["heading"], 1)}
            for mid, r in self.robots.items()
        }
        ball = {"x": round(self.ball_x, 1), "y": round(self.ball_y, 1)}
        return {"robots": robots, "ball": ball}
