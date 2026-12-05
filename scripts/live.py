"""Run a perception method on the live RealSense stream.

Keys: q quit, s save the current frame (needs --out).
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from perception_bench.frame import save_frame
from perception_bench.methods import build_method
from perception_bench.sources.realsense import CAM, RealSense
from perception_bench.viz import depth_to_rgb, draw_estimates, label


class HelpFormat(argparse.RawDescriptionHelpFormatter):
    """Keeps the description's line breaks; shows a default only when there is one."""
    def _get_help_string(self, action):
        if action.default in (None, False, "", argparse.SUPPRESS):
            return action.help
        return f"{action.help} (default: %(default)s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormat)
    ap.add_argument("--method", required=True, metavar="YAML", help="method config")
    ap.add_argument("--targets", default="", metavar="PHRASES",
                    help="comma-separated target phrases (leave out for a prompt-free model: shows everything)")
    ap.add_argument("--out", default=None, metavar="DIR", help="output folder for saved frames")
    ap.add_argument("--no-2d", action="store_true", help="hide masks and 2D boxes")
    ap.add_argument("--no-3d", action="store_true", help="hide 3D boxes")
    ap.add_argument("--no-info", action="store_true", help="hide the info bar")
    ap.add_argument("--width", type=int, default=640, metavar="PX", help="image width")
    ap.add_argument("--height", type=int, default=480, metavar="PX", help="image height")
    ap.add_argument("--fps", type=int, default=30, metavar="N", help="camera frame rate")
    ap.add_argument("--max-depth", type=float, default=2.0, metavar="M", help="depth view range in metres")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    cfg = yaml.safe_load(open(args.method))
    cfg["cam"] = CAM                                   # RealSense frames have one camera, "color"
    method = build_method(cfg)

    out_dir = Path(args.out) if args.out else None
    saved = len(list(out_dir.glob("*.npz"))) if out_dir and out_dir.exists() else 0
    with RealSense(args.width, args.height, args.fps) as cam:
        t_prev, fps, method_ms = time.perf_counter(), 0.0, 0.0
        while True:
            fr = cam.read()
            out = method(fr, targets)
            show2d = not args.no_2d                                                # masks + 2D boxes
            if targets:
                det = draw_estimates(fr, out.trace.get("detections", []), cam=CAM,     # everything seen: grey
                                     masks=show2d, boxes=show2d)
                det = draw_estimates(fr, out, cam=CAM, image=det,                      # best per target: coloured,
                                     masks=show2d, boxes=show2d, boxes3d=not args.no_3d)   # with its 3D box
            else:                                                                  # no targets: every detection,
                det = draw_estimates(fr, out.trace.get("detections", []), cam=CAM,     # coloured by class name
                                     masks=show2d, boxes=show2d, boxes3d=not args.no_3d, color_by_name=True)
            dep = depth_to_rgb(fr.cameras[CAM].depth, 0.0, args.max_depth)
            now = time.perf_counter()
            a = 0.1                                                                # smoothing: recent ~10 frames
            fps = (1 - a) * fps + a / max(now - t_prev, 1e-6) if fps else 1.0 / max(now - t_prev, 1e-6)
            method_ms = (1 - a) * method_ms + a * out.time_ms if method_ms else out.time_ms
            t_prev = now
            view = np.concatenate([det, dep], axis=1)
            if not args.no_info:
                info = f"{fps:.1f} fps | method {method_ms:.0f} ms | {len(out.trace.get('detections', []))} detections"
                if targets:
                    info += f" | targets {len({o.target for o in out.objects})}/{len(targets)}"
                view = label(view, f"{info} | q quit, s save")
            cv2.imshow("live", cv2.cvtColor(view, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and out_dir is None:
                print("no --out given, frame not saved")
            elif key == ord("s"):
                path = out_dir / f"{saved:05d}.npz"
                save_frame(fr, path)
                saved += 1
                print("saved", path)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
