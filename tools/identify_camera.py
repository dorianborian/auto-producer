"""
Interactive camera identification: for each camera OpenCV can actually open
(indices 0..max_index-1, live-verified -- not predicted from any device
list), shows its live feed one at a time so you can visually confirm which
physical device it is, then assigns that index to a role
(cambot1/cambot2/topdown) in config.json.

Windows doesn't guarantee OpenCV's numeric camera index stays stable across
reboots or reconnects, especially with virtual-camera software installed
(Iriun, DroidCam, OBS Virtual Cam, etc. all register their own capture
devices, and nothing guarantees their enumeration order relative to your
real cameras). This tool doesn't try to predict indices from a device list
-- it opens each one live so you SEE which physical camera it actually is,
which is the only thing that's actually reliable. If indices drift after a
reboot or reconnecting hardware, just re-run this; it takes under a minute.

Usage:
    python tools/identify_camera.py
    python tools/identify_camera.py --max-index 15
    python tools/identify_camera.py --config config.json

Controls (while a camera's window is focused):
    1   assign this camera to cambot1
    2   assign this camera to cambot2
    3   assign this camera to topdown
    s   skip this camera (leave config unchanged for it)
    q / ESC   quit entirely (keeps any assignments made so far)

IMPORTANT: stop the main app (and any other tool holding a camera open,
e.g. tools/test_cambot.py) first -- this opens its own handle on every
camera index it finds and will conflict with anything else that already
has one open.
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import ConfigManager

ROLE_KEYS = {ord('1'): "cambot1", ord('2'): "cambot2", ord('3'): "topdown"}


def probe_cameras(max_index):
    """Try opening indices 0..max_index-1, return {index: cv2.VideoCapture}
    for the ones that actually deliver a frame (same approach as
    tools/list_cameras.py)."""
    caps = {}
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        opened = False
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                caps[idx] = cap
                opened = True
        if not opened:
            cap.release()
    return caps


def main():
    parser = argparse.ArgumentParser(
        description="Interactively assign cameras to roles by live-verified index",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--config", default="config.json", help="path to config.json")
    parser.add_argument("--max-index", type=int, default=10,
                        help="highest camera index to probe (default: 10)")
    args = parser.parse_args()

    print(__doc__)
    print(f"[Identify] Probing indices 0..{args.max_index - 1} "
         f"(this can take a few seconds)...")
    caps = probe_cameras(args.max_index)
    if not caps:
        raise SystemExit("No cameras found. Try a higher --max-index, and make sure "
                         "nothing else already has them open.")
    print(f"[Identify] Found {len(caps)} camera(s): {sorted(caps.keys())}\n")

    config = ConfigManager(args.config)
    assignments = {}   # role -> index

    quit_all = False
    for idx in sorted(caps.keys()):
        if quit_all:
            break
        cap = caps[idx]
        win = f"Identify: index {idx}"
        cv2.namedWindow(win)
        print(f"[Identify] Showing index {idx} -- look at the window to see "
             f"which physical camera this is.")
        print("  1=cambot1  2=cambot2  3=topdown  s=skip  q=quit")

        while True:
            ok, frame = cap.read()
            if ok:
                cv2.putText(frame, f"index {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           0.9, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, "1=cambot1  2=cambot2  3=topdown  s=skip  q=quit",
                           (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                           (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in ROLE_KEYS:
                role = ROLE_KEYS[key]
                assignments[role] = idx
                print(f"  -> assigned index {idx} to {role}")
                break
            elif key == ord('s'):
                print(f"  -> skipped index {idx}")
                break
            elif key in (ord('q'), 27):
                quit_all = True
                break

        cv2.destroyWindow(win)

    for cap in caps.values():
        cap.release()

    if not assignments:
        print("\n[Identify] No assignments made; config.json left unchanged.")
        return

    print("\n[Identify] Writing assignments to", args.config)
    for role, idx in assignments.items():
        if config.get(f"cameras.{role}") is None:
            print(f"  WARNING: cameras.{role} doesn't exist in config -- skipping "
                 f"(check the role name matches an existing camera key).")
            continue
        config.set(f"cameras.{role}.capture_index", idx)
        # Clear any stale pin from an earlier run -- it isn't used to derive
        # the index anymore and a leftover bad value would only confuse
        # things if this config schema grows a real per-device pin later.
        config.set(f"cameras.{role}.usb_instance_id", None)
        print(f"  cameras.{role}.capture_index = {idx}")
    config.save_config()
    print("\nDone. Restart the app (Apply & Restart, or a fresh launch) to pick this up.")


if __name__ == "__main__":
    main()
