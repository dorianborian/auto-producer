"""
Camera index scanner: opens every camera device it can find and shows its
live feed labeled with its OpenCV index (and, if it matches something in
config.json, which camera/role that is) -- useful for figuring out which
physical camera is at which index before wiring it up in the Cameras/ESP32/
Vision tabs.

Usage:
    python tools/list_cameras.py
    python tools/list_cameras.py --max-index 15
    python tools/list_cameras.py --config config.json

Controls:
    q / ESC   quit (closes all windows)

IMPORTANT: this opens its own capture handle on every camera index it finds.
Stop the main app (or any other tool holding a camera open, e.g.
tools/test_cambot.py) first -- most drivers don't allow two concurrent opens
of the same physical camera, and you'll get grab-frame errors on both if you
don't.
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def find_config_labels(config_path):
    """Map capture index -> list of config roles that use it, e.g.
    {0: ["cameras.topdown (Top-Down)", "vision.camera_index (ArUco/ball)"]}."""
    labels = {}
    try:
        from utils.config import ConfigManager
        config = ConfigManager(config_path)
    except Exception as exc:
        print(f"[Cameras] (no config cross-reference: {exc})")
        return labels

    def add(idx, name):
        labels.setdefault(idx, []).append(name)

    for key, cfg in config.get("cameras", {}).items():
        idx = cfg.get("capture_index")
        if idx is not None:
            add(idx, f"cameras.{key} ({cfg.get('name', key)})")
    vidx = config.get("vision.camera_index")
    if vidx is not None:
        add(vidx, "vision.camera_index (ArUco/ball)")
    return labels


def probe_cameras(max_index):
    """Try opening indices 0..max_index-1, return {index: cv2.VideoCapture}
    for the ones that actually deliver a frame."""
    caps = {}
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        opened = False
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                caps[idx] = cap
                opened = True
                print(f"[Cameras] index {idx}: OK")
        if not opened:
            cap.release()
    return caps


def main():
    parser = argparse.ArgumentParser(
        description="Show every camera's live feed labeled by index",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--max-index", type=int, default=10,
                        help="highest camera index to probe (default: 10)")
    parser.add_argument("--config", default="config.json",
                        help="config.json to cross-reference indices against "
                             "(default: config.json)")
    args = parser.parse_args()

    labels = find_config_labels(args.config)

    print(f"[Cameras] Probing indices 0..{args.max_index - 1} "
         f"(this can take a few seconds)...")
    caps = probe_cameras(args.max_index)
    if not caps:
        raise SystemExit("No cameras found. Try a higher --max-index, check the "
                         "cameras are plugged in, and make sure nothing else "
                         "(the main app, test_cambot.py) already has them open.")

    print(f"\n[Cameras] Found {len(caps)} camera(s): {sorted(caps.keys())}")
    for idx in sorted(caps.keys()):
        tag = ", ".join(labels.get(idx, [])) or "(not used in config.json)"
        print(f"  index {idx}: {tag}")
    print("\nPress q or ESC in any window to quit.")

    windows = {idx: f"Camera index {idx}" for idx in caps}
    for name in windows.values():
        cv2.namedWindow(name)

    try:
        while True:
            for idx, cap in caps.items():
                ok, frame = cap.read()
                if not ok:
                    continue
                label = ", ".join(labels.get(idx, [])) or "not in config.json"
                cv2.putText(frame, f"INDEX {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                           0.9, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(frame, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                           0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(windows[idx], frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
    finally:
        for cap in caps.values():
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
