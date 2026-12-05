"""Camera geometry shared by methods, metrics and viz (OpenCV convention: x right, y down, z forward).

K: (3, 3) intrinsics. E: (3, 4) extrinsics [R | t], world -> camera.
"""
from __future__ import annotations

import numpy as np


def project(K: np.ndarray, E: np.ndarray, p_world: np.ndarray) -> tuple[float, float, float]:
    """World point (3,) -> pixel (u, v) and depth z in the camera (z <= 0: behind the camera)."""
    u, v, z = K @ (E @ np.append(p_world, 1.0))
    return u / z, v / z, z


def depth_to_points(depth: np.ndarray, K: np.ndarray, E: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Back-project depth pixels (optionally only inside `mask`) to world points (N, 3)."""
    v, u = np.nonzero(mask if mask is not None else np.ones_like(depth, bool))
    z = depth[v, u].astype(np.float64)
    ok = np.isfinite(z) & (z > 0)
    u, v, z = u[ok], v[ok], z[ok]
    x = (u + 0.5 - K[0, 2]) * z / K[0, 0]          # +0.5: centre of the pixel
    y = (v + 0.5 - K[1, 2]) * z / K[1, 1]
    p_cam = np.stack([x, y, z], 1)
    R, t = E[:, :3], E[:, 3]
    return (p_cam - t) @ R                         # camera -> world: R^T (p - t)


def box_to_mask(box, shape) -> np.ndarray:
    """2D box (x1, y1, x2, y2) -> (H, W) bool mask, for methods that give boxes but no masks."""
    m = np.zeros(shape, bool)
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    m[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
    return m


def lift_mask(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, E: np.ndarray,
              erode_px: int = 2, depth_band: float = 0.10, min_points: int = 10) -> dict | None:
    """2D object mask + depth -> the object in 3D (world): points, center, size, R.

    - erode_px: shrink the mask first; its border pixels often see the background behind the object.
    - depth_band: keep only pixels within +-depth_band metres of the mask's median depth (drops
      background seen through or around the object; also makes box-shaped masks usable).
    - The box is axis-aligned in the world (R = identity) and spans the 2nd-98th percentile of the
      points; center is its middle. Only the visible surface is seen, so the center sits towards the
      camera side of the object.
    - Depth <= 0 or NaN means "no reading" (holes in real depth sensors) and is ignored.
    Returns None if fewer than min_points valid points remain."""
    if erode_px > 0:
        import cv2
        k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), k).astype(bool)
        if eroded.sum() >= min_points:             # tiny objects: keep the original mask
            mask = eroded
    if mask.sum() < min_points:
        return None
    z = depth[mask]
    valid = np.isfinite(z) & (z > 0)               # holes: no depth reading
    if valid.sum() < min_points:
        return None
    keep = mask.copy()
    keep[mask] = valid & (np.abs(z - np.median(z[valid])) < depth_band)
    pts = depth_to_points(depth, K, E, keep)
    if len(pts) < min_points:
        return None
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    return {"points": pts, "center": (lo + hi) / 2, "size": hi - lo, "R": np.eye(3)}
