"""Drawing and previewing frames.

    show_frame(frame)                          one frame: images, depth, ground-truth overlays
    contact_sheet(frames)                      many frames as thumbnails in one image
    make_video(frames, "demo_00.mp4")          frames as a video with overlays

The drawing functions return images (numpy arrays, RGB uint8) so they can be combined, saved or
shown anywhere; only show_frame uses matplotlib. Later the same functions draw method estimates
next to the ground truth.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.geometry import project

ROBOT_COLOR = (150, 150, 150)
TARGET_COLORS = [(255, 140, 0), (0, 200, 255), (255, 0, 200), (120, 255, 0), (255, 230, 0), (160, 90, 255)]
UNASKED_COLOR = (200, 200, 200)


def color_for(i: int) -> tuple[int, int, int]:
    """A fixed, distinct RGB colour per integer id (the same id always gets the same colour)."""
    r, g, b, _ = plt.get_cmap("tab10")(i % 10)
    return int(r * 255), int(g * 255), int(b * 255)


# ---- drawing primitives (image in, image out) -----------------------------------------------------

def overlay_mask(img: np.ndarray, mask: np.ndarray, color, alpha: float = 0.45) -> np.ndarray:
    out = img.copy()
    out[mask] = ((1 - alpha) * out[mask] + alpha * np.array(color)).astype(np.uint8)
    return out


def draw_box(img: np.ndarray, box, color, label: str | None = None, thickness: int = 2) -> np.ndarray:
    """box = (x1, y1, x2, y2) in pixels."""
    out = img.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(out, label, (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def draw_cross(img: np.ndarray, u: float, v: float, color, size: int = 6) -> np.ndarray:
    out = img.copy()
    cv2.drawMarker(out, (int(round(u)), int(round(v))), color, cv2.MARKER_CROSS, size * 2, 2)
    return out


def depth_to_rgb(depth: np.ndarray, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Depth (metres) as a colour image, near = dark."""
    vmin = float(np.min(depth)) if vmin is None else vmin
    vmax = float(np.max(depth)) if vmax is None else vmax
    d = np.clip((depth - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    return (plt.get_cmap("viridis")(d)[..., :3] * 255).astype(np.uint8)


# ---- ground truth ---------------------------------------------------------------------------------

def draw_gt(frame: Frame, cam: str = "agentview", masks: bool = True, boxes: bool = True,
            centers: bool = True, robot: bool = False, only_of_interest: bool = False) -> np.ndarray:
    """The camera image with the ground truth drawn on: masks, 2D boxes and names per object,
    and a cross where the object's true 3D position (its origin) projects."""
    view = frame.cameras[cam]
    img = view.rgb.copy()
    if view.seg is None:
        return img                                    # no ground truth (e.g. a real camera)
    if robot and frame.robot is not None:
        img = overlay_mask(img, np.isin(view.seg, frame.robot.seg_ids), ROBOT_COLOR, 0.35)
    for name, obj in frame.objects.items():
        if only_of_interest and name not in frame.objects_of_interest:
            continue
        color = color_for(obj.seg_id)
        mask = view.seg == obj.seg_id
        if masks and mask.any():
            img = overlay_mask(img, mask, color)
        if boxes:
            box = frame.box2d(name, cam)
            if box is not None:
                img = draw_box(img, box, color, name)
        if centers:
            u, v, z = project(view.K, view.E, obj.pos)
            if z > 0 and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                img = draw_cross(img, u, v, color)
    return img


# ---- method estimates -----------------------------------------------------------------------------

def draw_estimates(frame: Frame, objects: MethodOutput | list[ObjectEstimate], cam: str = "agentview",
                   masks: bool = True, boxes: bool = True, centers: bool = True,
                   image: np.ndarray | None = None) -> np.ndarray:
    """A method's objects drawn on the camera image (or on `image`, e.g. a ground-truth overlay).
    Colour = target index; objects that are not a target are grey. Works for a MethodOutput or any
    list of ObjectEstimate, so also for in-between results in MethodOutput.trace."""
    objs = objects.objects if isinstance(objects, MethodOutput) else objects
    view = frame.cameras[cam]
    img = (view.rgb if image is None else image).copy()
    for o in objs:
        color = UNASKED_COLOR if o.target is None else TARGET_COLORS[o.target % len(TARGET_COLORS)]
        if masks and o.mask is not None:
            img = overlay_mask(img, o.mask, color, 0.4)
        if boxes and o.box2d is not None:
            label = f"{'-' if o.target is None else o.target}: {o.name} {o.score:.2f}"
            img = draw_box(img, o.box2d, color, label)
        if centers and o.center is not None:
            u, v, z = project(view.K, view.E, o.center)
            if z > 0 and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                img = draw_cross(img, u, v, color)
    return img


def frame_title(frame: Frame) -> str:
    s = frame.source
    parts = [str(s[k]) for k in ("task", "demo", "step") if s.get(k) is not None]
    return " | ".join(parts) if parts else frame.instruction


def show_frame(frame: Frame, cams=None, figsize_per=4.5):
    """One frame as a grid: per camera the raw image, the ground-truth overlay and the depth."""
    cams = list(frame.cameras) if cams is None else list(cams)
    fig, ax = plt.subplots(len(cams), 3, figsize=(3 * figsize_per, len(cams) * figsize_per), squeeze=False)
    for r, cam in enumerate(cams):
        view = frame.cameras[cam]
        ax[r, 0].imshow(view.rgb); ax[r, 0].set_title(f"{cam}")
        ax[r, 1].imshow(draw_gt(frame, cam, robot=True)); ax[r, 1].set_title("ground truth")
        im = ax[r, 2].imshow(view.depth, cmap="viridis"); ax[r, 2].set_title("depth (m)")
        fig.colorbar(im, ax=ax[r, 2], fraction=0.046)
        for a in ax[r]:
            a.axis("off")
    fig.suptitle(f"{frame_title(frame)}\n\"{frame.instruction}\"", fontsize=10)
    fig.tight_layout()
    return fig


# ---- many frames ----------------------------------------------------------------------------------

def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def contact_sheet(frames: list[Frame], cam: str = "agentview", cols: int = 5, thumb: int = 256,
                  gt: bool = True) -> np.ndarray:
    """Many frames as a grid of thumbnails (RGB image), each labelled with its step."""
    tiles = []
    for fr in frames:
        img = draw_gt(fr, cam, centers=False) if gt else fr.cameras[cam].rgb
        img = cv2.resize(img, (thumb, thumb), interpolation=cv2.INTER_AREA)
        tiles.append(label(img, f"step {fr.source.get('step', '?')}"))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
    return np.concatenate(rows, axis=0)


def make_video(frames: list[Frame], path, cam: str = "agentview", fps: int = 5, gt: bool = True) -> Path:
    """Write frames as an .mp4 (mp4v codec: plays in VS Code / VLC; for GitHub, convert to H.264)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = frames[0].cameras[cam].rgb
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        img = draw_gt(fr, cam) if gt else fr.cameras[cam].rgb
        img = label(img, frame_title(fr))
        writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))   # OpenCV writes BGR
    writer.release()
    return path
