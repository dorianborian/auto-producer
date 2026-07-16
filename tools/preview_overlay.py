"""Standalone preview of the broadcast overlay -- no cameras or ESP32 needed.

Runs the real OverlayServer against a simulated WorldState and scripts a short
demo game so you can watch every graphic in a browser: the big scoreboard,
"first to N" pips, the countdown, goal confetti + score SFX, the occasional
sponsor card, and the winner takeover.

    .venv/Scripts/python.exe tools/preview_overlay.py

Then open the printed URL (default http://127.0.0.1:8899/program.html). Click
once in the page to unlock browser audio, then watch the scripted game. The
MJPEG program feed shows the synthetic field render so the overlay has a
moving background to composite over, exactly like the live program element.
"""

import os
import sys
import time
import threading
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import ConfigManager
from core.world_state import WorldState
from modules.simulator import MatchSimulator
from modules.feed_renderer import FeedRenderer
from modules.overlay_server import OverlayServer


def _score_in(world, side):
    """Drop the ball into a goal zone so update_goals scores it, then pull it
    back to the centre so the next shot can trigger again (the detector is
    edge-triggered on entering the zone)."""
    x_min, x_max, _, _ = world.goal_zone_cm(side)
    world.ball.x, world.ball.y, world.ball.visible = 0.0, 0.0, True
    world.ball.last_seen = time.monotonic()
    world.update_goals(30)
    world.ball.x = (x_min + x_max) / 2.0
    world.ball.last_seen = time.monotonic()
    world.update_goals(30)


def _demo(world):
    """Script a first-to-3 game on a loop so the browser always has something
    happening to look at."""
    while True:
        time.sleep(4)
        world.start_game(3, countdown_s=3)
        for _ in range(40):
            world.update_game()
            if world.game_state == "live":
                break
            time.sleep(0.1)
        side_cycle = ["left", "right", "left", "right", "left"]
        for side in side_cycle:
            if world.game_state != "live":
                break
            time.sleep(3.5)
            _score_in(world, side)
        time.sleep(7)          # linger on the winner takeover
        world.reset_match()


def main():
    cfg = ConfigManager(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "config.json"))
    cfg.set("simulation", True)
    cfg.set("match.teams", ["orange", "blue"])

    world = WorldState(cfg)
    world.active_camera = next((k for k, c in cfg.get("cameras", {}).items()
                                if c.get("type") == "fixed"), "topdown")
    sim = MatchSimulator(cfg)
    renderer = FeedRenderer(cfg, world, sim)
    server = OverlayServer(cfg, world, feed_renderer=renderer)
    server.start()

    # Keep the synthetic field moving so the program feed isn't a frozen frame.
    def _sim_loop():
        while True:
            sim.update()
            time.sleep(1 / 30.0)
    threading.Thread(target=_sim_loop, daemon=True).start()
    threading.Thread(target=_demo, args=(world,), daemon=True).start()

    url = server.url
    print("\n  Overlay preview running.")
    print(f"  Program element : {url}")
    print(f"  Scoreboard only : {server.scoreboard_url}")
    print("  Click once in the page to enable audio. Ctrl+C to stop.\n")
    if os.environ.get("PREVIEW_NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.stop()
        print("stopped.")


if __name__ == "__main__":
    main()
