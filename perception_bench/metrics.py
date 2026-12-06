"""Comparing a method's output with the ground truth.

    rows = evaluate(frame, out, gt)     # one row (dict) per target: found?, IoU, centre error, ...

Collect rows over many frames (e.g. into a pandas DataFrame) to get averages and failure cases.
"""
from __future__ import annotations

import numpy as np

from perception_bench.frame import Frame, MethodOutput


def iou_2d(a, b) -> float:
    """IoU of two boxes (x1, y1, x2, y2)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union > 0 else 0.0


def evaluate(frame: Frame, out: MethodOutput, gt: dict, cam: str | None = None) -> list[dict]:
    """One row per target that has a ground-truth object (gt = {target index: object name}).
    Metrics a method cannot produce are NaN.

    center_err_m compares with the object's origin as LIBERO defines it (often its base), so a method
    that predicts the 3D box centre has a small built-in offset; compare methods with each other."""
    cam = frame.camera_name(cam)
    rows = []
    for t, name in gt.items():
        if name is None:
            continue
        est = out.for_target(t)
        gt_box = frame.box2d(name, cam)
        row = {
            "target": t, "gt_object": name,
            "visible_px": int(frame.mask(name, cam).sum()),
            "found": est is not None,
            "score": est.score if est is not None else np.nan,
            "iou_2d": np.nan, "mask_iou": np.nan, "center_err_m": np.nan,
        }
        if est is not None:
            if est.box2d is not None and gt_box is not None:
                row["iou_2d"] = iou_2d(est.box2d, gt_box)
            if est.mask is not None:
                row["mask_iou"] = mask_iou(est.mask, frame.mask(name, cam))
            if est.center is not None:
                row["center_err_m"] = float(np.linalg.norm(est.center - frame.objects[name].pos))
        rows.append(row)
    return rows
