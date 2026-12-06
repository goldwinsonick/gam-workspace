"""The shared frame format: what every source produces and every method and metric reads.

A Frame is one moment of a scene: the sensor data a perception method gets as input
(images, depth, camera calibration, instruction) and the ground truth to compare against
(object poses, segmentation, robot parts). Sources without ground truth (a real camera)
leave `objects` empty and `seg` as None.

    save_frame(frame, "data/perception_bench/libero_object_v1/frames/xyz.npz")
    frame = load_frame("data/perception_bench/libero_object_v1/frames/xyz.npz")
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class CameraView:
    """One camera's images and calibration."""
    rgb: np.ndarray                  # (H, W, 3) uint8, upright
    depth: np.ndarray                # (H, W) float32, metres
    K: np.ndarray                    # (3, 3) intrinsics
    E: np.ndarray                    # (3, 4) extrinsics, world -> camera, OpenCV axes
    seg: Optional[np.ndarray] = None  # (H, W) int32 instance ids (ground truth; None for real cameras)


@dataclass
class ObjectGT:
    """Ground truth for one object."""
    seg_id: int                      # its pixel value in CameraView.seg
    pos: np.ndarray                  # (3,) world, metres (the object's origin, often its base)
    quat: np.ndarray                 # (4,) world orientation, xyzw


@dataclass
class RobotState:
    joint_pos: np.ndarray            # (7,) radians
    eef_pos: np.ndarray              # (3,) end effector, world, metres
    eef_quat: np.ndarray             # (4,) end effector orientation, xyzw
    gripper_qpos: np.ndarray         # (2,) finger positions
    seg_ids: list[int] = field(default_factory=list)   # pixel ids of arm, mount, gripper


@dataclass
class Frame:
    instruction: str
    cameras: dict[str, CameraView]
    objects: dict[str, ObjectGT] = field(default_factory=dict)
    robot: Optional[RobotState] = None
    objects_of_interest: list[str] = field(default_factory=list)   # the task's objects
    id_to_name: dict[int, str] = field(default_factory=dict)       # every pixel id, robot parts included
    sim_state: Optional[np.ndarray] = None   # simulator only: set_init_state(sim_state) recreates the frame
    source: dict = field(default_factory=dict)   # where it came from, e.g. {"task": ..., "demo": ..., "step": ...}

    def camera_name(self, cam: Optional[str] = None) -> str:
        """cam if given, else the frame's first camera ("agentview" for LIBERO, "color" for RealSense).
        Every `cam` argument in perception_bench defaults to None and goes through here."""
        if cam is None:
            return next(iter(self.cameras))
        if cam not in self.cameras:
            raise KeyError(f"camera {cam!r} not in this frame; it has {list(self.cameras)}")
        return cam

    def mask(self, obj_name: str, cam: Optional[str] = None) -> np.ndarray:
        """Ground-truth mask (H, W) bool of one object in one camera."""
        return self.cameras[self.camera_name(cam)].seg == self.objects[obj_name].seg_id

    def box2d(self, obj_name: str, cam: Optional[str] = None) -> Optional[np.ndarray]:
        """Ground-truth 2D box (x1, y1, x2, y2) in pixels: the extent of the object's visible pixels.
        None if the object is not visible in this camera."""
        ys, xs = np.nonzero(self.mask(obj_name, cam))
        if len(xs) == 0:
            return None
        return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


# ---- method input / output ------------------------------------------------------------------------
# Input: the frame + targets, a list of phrases of the objects to find/track, e.g.
# ["moka pot", "moka pot", "stove"]. A target is identified by its index in the list; the same phrase
# twice means two different instances. Methods know nothing about what the targets are for.

@dataclass
class ObjectEstimate:
    """One object a method found. Fields a method cannot produce stay None."""
    target      : Optional[int] = None                  # index of the target it is (0, 1, ...); None = seen but not a target
    name        : str = ""                              # what the method calls it (the phrase, a class name, ...)
    score       : float = 1.0
    box2d       : Optional[np.ndarray] = None           # (4,) x1, y1, x2, y2, pixels (in the main camera)
    mask        : Optional[np.ndarray] = None           # (H, W) bool
    center      : Optional[np.ndarray] = None           # (3,) world, metres
    size        : Optional[np.ndarray] = None           # (3,) 3D box extents, metres
    R           : Optional[np.ndarray] = None           # (3, 3) 3D box rotation, world (columns = box axes)
    points      : Optional[np.ndarray] = None           # (N, 3) object point cloud, world
    extras      : dict = field(default_factory=dict)    # method-specific (click point, class id, track id, ...)


@dataclass
class MethodOutput:
    objects     : list[ObjectEstimate]
    depth       : Optional[np.ndarray] = None     # (H, W) depth the method predicted, metres, if any
    features    : Optional[np.ndarray] = None  # backbone features, if any
    time_ms     : float = 0.0                   # filled by Method.__call__
    trace       : dict = field(default_factory=dict)   # in-between results, free-form (lists of ObjectEstimate where possible)

    def for_target(self, i: int) -> Optional[ObjectEstimate]:
        """The highest-scoring object for target i, or None."""
        cands = [o for o in self.objects if o.target == i]
        return max(cands, key=lambda o: o.score) if cands else None


# ---- save / load ----------------------------------------------------------------------------------
# One compressed .npz per frame. Arrays are stored under path-like keys ("cam/agentview/rgb",
# "obj/basket_1/pos", ...); everything that is not an array goes into one JSON string under "meta".
# Depth is stored as uint16 millimetres (what depth sensors measure; ~3x smaller than float32 metres)
# and loaded back as float32 metres. Files saved earlier with float32 metres still load: the array's
# dtype says which it is.

def _depth_to_mm(depth: np.ndarray) -> np.ndarray:
    """float metres -> uint16 millimetres. No reading (<= 0 or NaN) stays 0; capped at 65.535 m."""
    d = np.nan_to_num(np.asarray(depth, np.float64), nan=0.0, posinf=0.0)
    return np.clip(np.round(d * 1000.0), 0, 65535).astype(np.uint16)


def _depth_from_file(d: np.ndarray) -> np.ndarray:
    return d.astype(np.float32) / 1000.0 if d.dtype == np.uint16 else d.astype(np.float32)


def save_frame(frame: Frame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for cam, v in frame.cameras.items():
        arrays[f"cam/{cam}/rgb"] = v.rgb
        arrays[f"cam/{cam}/depth"] = _depth_to_mm(v.depth)
        arrays[f"cam/{cam}/K"] = v.K
        arrays[f"cam/{cam}/E"] = v.E
        if v.seg is not None:
            arrays[f"cam/{cam}/seg"] = v.seg
    for name, o in frame.objects.items():
        arrays[f"obj/{name}/pos"] = o.pos
        arrays[f"obj/{name}/quat"] = o.quat
    if frame.robot is not None:
        for k in ("joint_pos", "eef_pos", "eef_quat", "gripper_qpos"):
            arrays[f"robot/{k}"] = getattr(frame.robot, k)
    if frame.sim_state is not None:
        arrays["sim_state"] = frame.sim_state

    meta = {
        "instruction": frame.instruction,
        "cameras": list(frame.cameras),
        "depth_unit": "mm",                       # for people reading the file; loading uses the dtype
        "object_seg_ids": {name: o.seg_id for name, o in frame.objects.items()},
        "robot_seg_ids": frame.robot.seg_ids if frame.robot is not None else None,
        "objects_of_interest": frame.objects_of_interest,
        "id_to_name": {str(k): v for k, v in frame.id_to_name.items()},   # JSON keys must be strings
        "source": frame.source,
    }
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def load_frame(path) -> Frame:
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    meta = json.loads(str(a["meta"]))

    cameras = {
        cam: CameraView(rgb=a[f"cam/{cam}/rgb"], depth=_depth_from_file(a[f"cam/{cam}/depth"]),
                        K=a[f"cam/{cam}/K"], E=a[f"cam/{cam}/E"], seg=a.get(f"cam/{cam}/seg"))
        for cam in meta["cameras"]
    }
    objects = {
        name: ObjectGT(seg_id=sid, pos=a[f"obj/{name}/pos"], quat=a[f"obj/{name}/quat"])
        for name, sid in meta["object_seg_ids"].items()
    }
    robot = None
    if meta["robot_seg_ids"] is not None:
        robot = RobotState(joint_pos=a["robot/joint_pos"], eef_pos=a["robot/eef_pos"],
                           eef_quat=a["robot/eef_quat"], gripper_qpos=a["robot/gripper_qpos"],
                           seg_ids=meta["robot_seg_ids"])
    return Frame(
        instruction=meta["instruction"],
        cameras=cameras,
        objects=objects,
        robot=robot,
        objects_of_interest=meta["objects_of_interest"],
        id_to_name={int(k): v for k, v in meta["id_to_name"].items()},
        sim_state=a.get("sim_state"),
        source=meta["source"],
    )
