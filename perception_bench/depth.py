"""Depth for a frame, from the sensor or from a model: always (H, W) metres at the image's resolution.

    depth = DepthEstimator("sensor")
    depth = DepthEstimator("da3", weights="weights/DA3METRIC-LARGE")
    d = depth(frame)                              # cam=None: the frame's first camera

Modes:
- sensor: the frame's own depth (simulator / RGB-D camera).
- da3:    Depth Anything 3 from the RGB image alone. Only metric models give metres:
          DA3METRIC-*  outputs "canonical" depth: metres = focal_px * output / 300 (focal at the
                       resolution the model ran at, process_res);
          DA3NESTED-*  outputs metres directly.
          weights must be a local folder (hf download <id> --local-dir weights/<name>); nothing is
          downloaded here.
Model packages are imported only in their own mode, so "sensor" needs nothing extra.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perception_bench.frame import Frame


class DepthEstimator:
    def __init__(self, mode: str = "sensor", weights: str | None = None, device: str | None = None,
                 process_res: int = 504):
        self.mode = mode
        if mode == "sensor":
            return
        if mode == "da3":
            if weights is None or not Path(weights).exists():
                raise FileNotFoundError(
                    f"DA3 weights folder {weights!r} not found. Download it first, e.g.\n"
                    f"  hf download depth-anything/DA3METRIC-LARGE --local-dir weights/DA3METRIC-LARGE")
            name = Path(weights).name.upper()
            if "METRIC" in name:
                self.scale = "focal"
            elif "NESTED" in name:
                self.scale = "metres"
            else:
                raise ValueError(f"{weights}: not a metric DA3 model (relative depth cannot be lifted to metres)")
            import torch
            from depth_anything_3.api import DepthAnything3
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = DepthAnything3.from_pretrained(str(weights)).to(device=self.device).eval()
            self.process_res = process_res
            return
        raise ValueError(f"unknown depth mode {mode!r}")

    def __call__(self, frame: Frame, cam: str | None = None) -> np.ndarray:
        view = frame.cameras[frame.camera_name(cam)]
        if self.mode == "sensor":
            return view.depth

        # da3
        H, W = view.rgb.shape[:2]
        with self.torch.inference_mode():
            pred = self.model.inference([view.rgb], process_res=self.process_res)
        raw = np.asarray(pred.depth[0], np.float32)            # (h, w) at the processed resolution
        if self.scale == "focal":
            h, w = raw.shape
            focal = (view.K[0, 0] * w / W + view.K[1, 1] * h / H) / 2   # focal in processed pixels
            raw = focal * raw / 300.0
        return cv2.resize(raw, (W, H), interpolation=cv2.INTER_LINEAR)
