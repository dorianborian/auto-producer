import os
import json
import time
import threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

_OVERLAY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "gui", "overlay")
_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "gui", "assets")
_SPONSORS_DIR = os.path.join(_ASSETS_DIR, "sponsors")


def _sponsor_urls():
    """List sponsor logo image URLs (served under /assets/sponsors/), so the
    overlay picks up whatever's dropped in gui/assets/sponsors with no config.
    Sorted for a stable rotation order."""
    try:
        files = sorted(f for f in os.listdir(_SPONSORS_DIR)
                       if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg")))
    except OSError:
        return []
    return [f"/assets/sponsors/{f}" for f in files]


def _team_display(config, team_key):
    """Resolve a team key's broadcast identity: configured display
    name/abbreviation/color (config: teams.<key>), falling back to a
    capitalised name / first-3-letters abbreviation / that team's first
    robot's colour if the team isn't in the 'teams' config section."""
    cfg = config.get(f"teams.{team_key}", {}) if team_key else {}
    display = cfg.get("display") or (team_key.title() if team_key else "-")
    abbr = cfg.get("abbr") or (team_key[:3].upper() if team_key else "-")
    color = cfg.get("color")
    if not color:
        for r in config.get("robots", []):
            if r.get("team") == team_key:
                color = r.get("color")
                break
    return {"key": team_key, "display": display, "abbr": abbr, "color": color or "#888888"}


class _Handler(SimpleHTTPRequestHandler):
    """Serves gui/overlay/* (the scoreboard page) at the site root, gui/assets/*
    (shared with the desktop GUI -- e.g. logo.png) under /assets/, and a JSON
    snapshot of the match at /api/state that the overlay page polls."""

    def translate_path(self, path):
        path = path.split("?", 1)[0].split("#", 1)[0]
        if path.startswith("/assets/"):
            return os.path.join(_ASSETS_DIR, path[len("/assets/"):].lstrip("/"))
        return os.path.join(_OVERLAY_DIR, path.lstrip("/") or "scoreboard.html")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            self._serve_state()
        elif path == "/program.mjpg":
            self._serve_program_stream()
        elif self.path == "/":
            self.path = "/program.html"
            super().do_GET()
        else:
            super().do_GET()

    def _serve_state(self):
        config, world = self.server.overlay_config, self.server.overlay_world
        snap = world.snapshot()
        match_teams = snap.get("match_teams") or []
        left_team = match_teams[0] if len(match_teams) > 0 else None
        right_team = match_teams[1] if len(match_teams) > 1 else None

        elapsed = int(snap.get("match_elapsed_s", 0))
        clock = f"{elapsed // 60:02d}:{elapsed % 60:02d}"

        winner_side = snap.get("winner_side")
        winner = None
        if winner_side:
            wteam = left_team if winner_side == "left" else right_team
            winner = {"side": winner_side, **_team_display(config, wteam),
                      "score": snap["score"][winner_side]}

        state = {
            "left": {**_team_display(config, left_team), "score": snap["score"]["left"]},
            "right": {**_team_display(config, right_team), "score": snap["score"]["right"]},
            "clock": clock,
            "elapsed_s": snap.get("match_elapsed_s", 0),
            "running": snap["running"],
            "paused": self.server.overlay_is_paused(),
            "tick": snap["tick"],
            # Game/round controller state -> countdown + winner + "first to N".
            "game_state": snap.get("game_state", "idle"),
            "win_target": snap.get("win_target", 0),
            "countdown_remaining": snap.get("countdown_remaining", 0.0),
            "countdown_total": snap.get("countdown_total", 0),
            "winner": winner,
            "sponsors": self.server.overlay_sponsors,
            # Recent events let the page trigger goal/kick animations exactly
            # once each (it dedupes by "t", the monotonic timestamp) without
            # the server needing to track per-client delivery state.
            "events": snap["events"],
        }
        body = json.dumps(state).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_program_stream(self):
        """Stream the live PROGRAM feed (whatever camera the director has on
        air) as MJPEG, so a single OBS Browser Source -- or any browser --
        shows the composited output with no OBS scene switching. The active
        camera is read fresh from WorldState each frame, so the director's cuts
        appear here automatically.
        """
        import cv2
        renderer = self.server.overlay_renderer
        if renderer is None:
            self.send_error(503, "No feed renderer available")
            return
        config, world = self.server.overlay_config, self.server.overlay_world
        w = int(config.get("overlay.program_width", 1280))
        h = int(config.get("overlay.program_height", 720))
        fps = max(1, int(config.get("overlay.program_fps", 25)))
        quality = int(config.get("overlay.program_quality", 80))
        frame_dt = 1.0 / fps
        boundary = "apframe"

        try:
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Content-Type",
                             f"multipart/x-mixed-replace; boundary={boundary}")
            self.end_headers()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

        while True:
            start = time.monotonic()
            try:
                snap = world.snapshot()
                cam = snap.get("active_camera") or self.server.overlay_default_cam
                if cam is None:
                    cam = next(iter(snap.get("cameras") or {}), None)
                bgr = renderer.render(cam, w, h, snap, clean=True)
                ok, buf = cv2.imencode(".jpg", bgr,
                                       [cv2.IMWRITE_JPEG_QUALITY, quality])
                if not ok:
                    continue
                data = buf.tobytes()
                self.wfile.write(b"--" + boundary.encode() + b"\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode())
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                break   # client (OBS/browser) closed the stream
            except Exception as exc:
                print(f"[Overlay] program stream error: {exc}")
                break
            time.sleep(max(0.0, frame_dt - (time.monotonic() - start)))

    def log_message(self, fmt, *args):
        pass   # the default per-request stderr logging is just noise here


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class OverlayServer:
    """Local HTTP server for the broadcast web element.

    OBS Browser Sources load a real URL, not something the desktop GUI can
    push pixels into directly -- so the output lives outside the tkinter app
    entirely as a small static site served here. It provides two pages:

      * /program.html -- the full realtime PROGRAM element: the active camera
        feed (MJPEG at /program.mjpg) composited under the scoreboard and
        effects. This is the single OBS Browser Source that replaces per-camera
        scenes -- the webcams stream into Auto Producer, which composites the
        active camera + overlays and streams the finished picture back out.
      * /scoreboard.html -- the transparent scoreboard bar only, kept for use
        as a lightweight overlay on top of a separately-captured feed.

    Both poll /api/state a few times a second and re-render with CSS
    animations on change. Simulation-agnostic: it serves whatever WorldState
    currently holds, real or simulated, so it works the same in both modes.
    """

    def __init__(self, config, world, is_paused=None, feed_renderer=None):
        self.config = config
        self.world = world
        self.is_paused = is_paused or (lambda: False)
        self.feed_renderer = feed_renderer
        self.enabled = config.get("overlay.enabled", True)
        self.host = config.get("overlay.host", "127.0.0.1")
        self.port = config.get("overlay.port", 8899)

        # Fallback PROGRAM camera before the director has picked one: the first
        # fixed (wide) camera, else the first camera configured.
        cams = config.get("cameras", {})
        self.default_cam = next(
            (k for k, c in cams.items() if c.get("type") == "fixed"),
            next(iter(cams), None))

        self._httpd = None
        self._thread = None

    @property
    def url(self):
        """The full PROGRAM element -- the single OBS Browser Source."""
        return f"http://{self.host}:{self.port}/program.html"

    @property
    def scoreboard_url(self):
        """Transparent scoreboard-only overlay (legacy separate source)."""
        return f"http://{self.host}:{self.port}/scoreboard.html"

    def start(self):
        if not self.enabled:
            return
        try:
            self._httpd = _Server((self.host, self.port), _Handler)
            self._httpd.overlay_config = self.config
            self._httpd.overlay_world = self.world
            self._httpd.overlay_is_paused = self.is_paused
            self._httpd.overlay_renderer = self.feed_renderer
            self._httpd.overlay_default_cam = self.default_cam
            self._httpd.overlay_sponsors = _sponsor_urls()
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
            print(f"[Overlay] Program element at {self.url}")
            print(f"[Overlay] Scoreboard-only overlay at {self.scoreboard_url}")
        except OSError as exc:
            print(f"[Overlay] Could not start server on {self.host}:{self.port} ({exc}); "
                 f"scoreboard overlay unavailable this session.")
            self._httpd = None

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None
