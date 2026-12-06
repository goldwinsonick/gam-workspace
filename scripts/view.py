"""Play a folder of .npz frames (a recorded take, or exported LIBERO frames), or write it to an mp4.

Keys: space pause/play, left/right step while paused, q quit.
Shows rgb | depth. With --method, the method runs on the frames in order (as on a live stream, so
trackers work) and what it found is drawn on the rgb; once run, a frame is shown again from memory.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from perception_bench.frame import load_frame
from perception_bench.viz import depth_to_rgb, draw_gt, draw_output, label, output_info

LEFT, RIGHT = 65361, 65363          # arrow key codes from cv2.waitKeyEx (Linux)


class HelpFormat(argparse.RawDescriptionHelpFormatter):
    """Keeps the description's line breaks; shows a default only when there is one."""
    def _get_help_string(self, action):
        if action.default in (None, False, "", argparse.SUPPRESS):
            return action.help
        return f"{action.help} (default: %(default)s)"


def render(path: Path, cam: str, args, text: str, method=None, targets=()) -> np.ndarray:
    """One frame as a BGR image: rgb (+ ground truth, + method output) | depth, with an info bar."""
    fr = load_frame(path)
    v = fr.cameras[cam]
    rgb = draw_gt(fr, cam) if args.gt else v.rgb
    if method is not None:
        out = method(fr, list(targets))
        rgb = draw_output(fr, out, list(targets), cam, masks=not args.no_2d, boxes=not args.no_2d,
                          boxes3d=not args.no_3d, image=rgb)
        text += f" | method {out.time_ms:.0f} ms | {output_info(out, list(targets))}"
    img = np.concatenate([rgb, depth_to_rgb(v.depth, 0.0, args.max_depth)], axis=1)
    return cv2.cvtColor(label(img, f"{cam} | {text}"), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormat)
    ap.add_argument("folder", help="folder of .npz frames")
    ap.add_argument("--save", default=None, metavar="FILE", help="write an mp4 instead of playing")
    ap.add_argument("--fps", type=int, default=10, metavar="N", help="playback / video frame rate")
    ap.add_argument("--cam", default=None, metavar="NAME", help="camera (default: the frame's first camera)")
    ap.add_argument("--gt", action="store_true", help="draw ground-truth overlays (simulator frames)")
    ap.add_argument("--method", default=None, metavar="YAML", help="method config to run on the frames")
    ap.add_argument("--targets", default="", metavar="PHRASES",
                    help="comma-separated target phrases for --method (leave out for a prompt-free model)")
    ap.add_argument("--no-2d", action="store_true", help="hide the method's masks and 2D boxes")
    ap.add_argument("--no-3d", action="store_true", help="hide the method's 3D boxes")
    ap.add_argument("--max-depth", type=float, default=2.0, metavar="M", help="depth view range in metres")
    args = ap.parse_args()

    paths = sorted(Path(args.folder).glob("*.npz"))
    if not paths:
        raise SystemExit(f"no .npz frames in {args.folder}")
    cam = args.cam or next(iter(load_frame(paths[0]).cameras))
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    method = None
    if args.method:
        from perception_bench.methods import build_method
        cfg = yaml.safe_load(open(args.method))
        cfg["cam"] = cam
        method = build_method(cfg)

    def frame(i: int, state: str = "") -> np.ndarray:
        return render(paths[i], cam, args, f"{paths[i].name} | {i + 1}/{len(paths)}{state}", method, targets)

    if args.save:
        writer = None
        for i in range(len(paths)):
            img = frame(i)
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                         (img.shape[1], img.shape[0]))
            writer.write(img)
        writer.release()
        print(f"wrote {len(paths)} frames to {args.save}")
        return

    # With a method each frame is run once, in order, and kept (as JPEG, to save memory): stepping back
    # or looping replays what the method produced instead of feeding it frames out of order.
    cache = {}
    def show(i: int) -> np.ndarray:
        if method is None:
            return frame(i)
        for j in range(len(cache), i + 1):
            cache[j] = cv2.imencode(".jpg", frame(j), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        return cv2.imdecode(cache[i], cv2.IMREAD_COLOR)

    i, playing, delay = 0, True, max(1, int(1000 / args.fps))
    while True:
        img = show(i)
        if not playing:                                       # bottom-left, so the info bar stays readable
            cv2.putText(img, "paused | left/right step, space play", (4, img.shape[0] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("view", img)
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
