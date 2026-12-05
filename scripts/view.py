"""Play a folder of .npz frames (a recorded take, or exported LIBERO frames), or write it to an mp4.

Keys: space pause/play, left/right step while paused, q quit.
Shows rgb | depth.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from perception_bench.frame import load_frame
from perception_bench.viz import depth_to_rgb, draw_gt, label

LEFT, RIGHT = 65361, 65363          # arrow key codes from cv2.waitKeyEx (Linux)


class HelpFormat(argparse.RawDescriptionHelpFormatter):
    """Keeps the description's line breaks; shows a default only when there is one."""
    def _get_help_string(self, action):
        if action.default in (None, False, "", argparse.SUPPRESS):
            return action.help
        return f"{action.help} (default: %(default)s)"


def render(path: Path, cam: str | None, max_depth: float, text: str, gt: bool = False) -> np.ndarray:
    fr = load_frame(path)
    cam = cam or next(iter(fr.cameras))
    v = fr.cameras[cam]
    rgb = draw_gt(fr, cam) if gt else v.rgb
    img = np.concatenate([rgb, depth_to_rgb(v.depth, 0.0, max_depth)], axis=1)
    return cv2.cvtColor(label(img, f"{cam} | {text}"), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormat)
    ap.add_argument("folder", help="folder of .npz frames")
    ap.add_argument("--save", default=None, metavar="FILE", help="write an mp4 instead of playing")
    ap.add_argument("--fps", type=int, default=10, metavar="N", help="playback / video frame rate")
    ap.add_argument("--cam", default=None, metavar="NAME", help="camera (default: the frame's first camera)")
    ap.add_argument("--gt", action="store_true", help="draw ground-truth overlays (simulator frames)")
    ap.add_argument("--max-depth", type=float, default=2.0, metavar="M", help="depth view range in metres")
    args = ap.parse_args()

    paths = sorted(Path(args.folder).glob("*.npz"))
    if not paths:
        raise SystemExit(f"no .npz frames in {args.folder}")

    if args.save:
        writer = None
        for i, p in enumerate(paths):
            img = render(p, args.cam, args.max_depth, f"{p.name} | {i + 1}/{len(paths)}", args.gt)
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        writer.release()
        print(f"wrote {len(paths)} frames to {args.save}")
        return

    i, playing, delay = 0, True, max(1, int(1000 / args.fps))
    while True:
        state = "" if playing else " | paused"
        cv2.imshow("view", render(paths[i], args.cam, args.max_depth, f"{paths[i].name} | {i + 1}/{len(paths)}{state}", args.gt))
        key = cv2.waitKeyEx(delay if playing else 0)
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            playing = not playing
        elif key == RIGHT and not playing:
            i = min(i + 1, len(paths) - 1)
        elif key == LEFT and not playing:
            i = max(i - 1, 0)
        elif playing:
            i = (i + 1) % len(paths)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
