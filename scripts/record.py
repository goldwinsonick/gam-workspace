"""Record RealSense takes as .npz frames, with a live preview.

Keys: r start/stop a take, q quit.
Takes are saved to <out>/<name>/00000.npz, ...; further takes in the same run go to <name>_2, <name>_3, ...
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from perception_bench.frame import save_frame
from perception_bench.sources.realsense import CAM, RealSense
from perception_bench.viz import depth_to_rgb, label


class HelpFormat(argparse.RawDescriptionHelpFormatter):
    """Keeps the description's line breaks; shows a default only when there is one."""
    def _get_help_string(self, action):
        if action.default in (None, False, "", argparse.SUPPRESS):
            return action.help
        return f"{action.help} (default: %(default)s)"


def new_take_dir(out: Path, name: str) -> Path:
    """<out>/<name>, or <name>_2, _3, ... if that folder already exists."""
    d, n = out / name, 2
    while d.exists():
        d, n = out / f"{name}_{n}", n + 1
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormat)
    ap.add_argument("--out", required=True, metavar="DIR", help="output folder")
    ap.add_argument("--name", required=True, metavar="NAME", help="take name")
    ap.add_argument("--every", type=int, default=1, metavar="N", help="save every n-th frame")
    ap.add_argument("--instruction", default="", metavar="TEXT", help="instruction stored in each frame")
    ap.add_argument("--ir", action="store_true", help="also record the left infrared image")
    ap.add_argument("--width", type=int, default=640, metavar="PX", help="image width")
    ap.add_argument("--height", type=int, default=480, metavar="PX", help="image height")
    ap.add_argument("--fps", type=int, default=30, metavar="N", help="camera frame rate")
    ap.add_argument("--max-depth", type=float, default=2.0, metavar="M", help="depth preview range in metres")
    args = ap.parse_args()

    out = Path(args.out)
    recording, k, take_dir, i = False, 0, None, 0
    with RealSense(args.width, args.height, args.fps, ir=args.ir) as cam:
        while True:
            fr = cam.read(args.instruction)
            if recording and k % args.every == 0:
                # step = index in the take; the camera's own frame index is kept as camera_index
                fr.source.update(take=take_dir.name, camera_index=fr.source["step"], step=i)
                save_frame(fr, take_dir / f"{i:05d}.npz")
                i += 1
            k += 1

            v = fr.cameras[CAM]
            view = np.concatenate([v.rgb, depth_to_rgb(v.depth, 0.0, args.max_depth)], axis=1)
            status = f"REC {take_dir.name} ({i})" if recording else "preview"
            view = label(view, f"{status} | r start/stop, q quit")
            if recording:
                cv2.circle(view, (view.shape[1] - 15, 30), 8, (255, 0, 0), -1)
            cv2.imshow("record", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                if recording:
                    print(f"stopped: {i} frames in {take_dir}")
                break
            if key == ord("r"):
                recording = not recording
                if recording:
                    take_dir, i, k = new_take_dir(out, args.name), 0, 0
                    print(f"recording -> {take_dir}/")
                else:
                    print(f"stopped: {i} frames in {take_dir}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
