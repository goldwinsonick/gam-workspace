"""Grounding mask: which pixels the robot model gets to see.

    mask = grounding_mask(view, boxes, path, width_px=20)     # (H, W) bool, True = kept
    shown = view.rgb * mask[..., None]                          # black outside the mask

In : a CameraView (its shape, K, E), the 2D boxes to keep, a 3D path (world) or None.
Out: (H, W) bool: inside a box, or within width_px / 2 of the path projected into the image.

No MethodOutput: the caller picks the boxes (e.g. the targets' box2d) and the path (e.g. from plan_path).
Path segments with an end behind the camera are not drawn.
"""
from __future__ import annotations

import cv2
import numpy as np

from perception_bench.frame import CameraView
from perception_bench.geometry import project


def grounding_mask(view: CameraView, boxes, path: np.ndarray | None = None, width_px: int = 20) -> np.ndarray:
    """Pixels kept for the robot model: the boxes, and a band along the path.

    @param view      the camera: rgb gives the image size, K and E project the path.
    @param boxes     list of (4,) box2d (x1, y1, x2, y2), pixels: kept.
    @param path      (M, 3) world points, or None (boxes only).
    @param width_px  thickness of the kept band along the projected path, pixels.
    @return          (H, W) bool, True = kept.
    """
    H, W = view.rgb.shape[:2]
    mask = np.zeros((H, W), np.uint8)

    # 1. The boxes
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(mask, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, thickness=-1)

    # 2. The path: each segment projected into the image, drawn width_px thick
    if path is not None:
        pixels = [project(view.K, view.E, p) for p in path]              # (u, v, z) per point
        for (u0, v0, z0), (u1, v1, z1) in zip(pixels[:-1], pixels[1:]):
            if z0 <= 0 or z1 <= 0:
                # An end behind the camera: not drawn
                continue
            cv2.line(mask, (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1))), 1,
                     thickness=width_px)

    return mask.astype(bool)
