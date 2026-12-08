"""Perception, end to end, frame by frame: the method, then a path to the goal target, then the grounding mask.

    perception = Perception("configs/perception.yaml")
    perception.reset()                                   # a new sequence (take, demo, episode)
    for frame in frames:                                 # in order: trackers and filters remember earlier frames
        res = perception(frame, ["water bottle"], goal=0, start=[0.0, -0.5, 1.0])
        res.method_output.objects[0].box2d               # what the method found
        res.path                                         # (M, 3) world points, or None (res.status says why)

In : one config (yaml path or dict) when built; then per frame: the Frame, the target phrases, the goal target
     (index into targets; None = no path) and the start (3,) world (None = the robot's end effector).
Out: PerceptionOutput: method_output, path, status, start, goal, mask, grid, time_ms.

Config (one file, everything in it):
    cam:     camera to use; null = the frame's first camera
    method:  a method config: path to its yaml, or written inline (any method, e.g. a temporal_filter chain)
    planner: voxel, clearance, inflation_radius, cost_scaling, inflation_weight (see path_planner.voxel_grid),
             max_depth (scene pixels farther are not obstacles), margin (room around obstacles, start and goal)
    mask:    width_px, path (true = keep a band along the path too); leave the section out = no mask

Per frame:
    1. The method runs on the frame (every frame, also when there is no goal: trackers need every frame).
    2. Path, when goal is given:
         goal target not found         -> no path, status "goal not found"
         found, but no 3D center       -> no path, status "goal has no 3D center"
         otherwise                     -> obstacles = the depth points nearer than max_depth, without the goal
                                          target's own pixels; voxel grid around them, the start and the goal;
                                          plan_path from start to the goal's 3D center ("ok", or "no path")
    3. Grounding mask, when the config has a mask section: every target's box (and the path band if mask.path).
Depth for the obstacles: the method's own depth if it made one (e.g. Depth Anything 3), else the camera's.
"""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import yaml

from perception_bench.frame import Frame, MethodOutput
from perception_bench.geometry import box_to_mask, depth_to_points
from perception_bench.grounding_mask import grounding_mask
from perception_bench.methods import build_method
from perception_bench.path_planner import VoxelGrid, plan_path, voxel_grid

PLANNER_DEFAULTS = dict(voxel=0.02, clearance=0.03, inflation_radius=0.15, cost_scaling=20.0,
                        inflation_weight=10.0, max_depth=1.5, margin=0.10)
MASK_DEFAULTS = dict(width_px=20, path=False)


@dataclasses.dataclass
class PerceptionOutput:
    method_output : MethodOutput                 # what the method found: objects (box2d, center, size, mask, ...), depth, trace
    path          : np.ndarray | None = None     # (M, 3) world points from start to goal; None = no path (see status)
    status        : str = "no goal"              # "ok" | "no goal" | "goal not found" | "goal has no 3D center" | "no path"
    start         : np.ndarray | None = None     # (3,) the start used, world
    goal          : np.ndarray | None = None     # (3,) the goal used (the goal target's 3D center), world
    mask          : np.ndarray | None = None     # (H, W) bool grounding mask, True = kept; None = no mask section
    grid          : VoxelGrid | None = None      # the voxel grid the path was planned on (for viz); None = not planned
    time_ms      : dict = dataclasses.field(default_factory=dict)   # {"method": ..., "planner": ...}


class Perception:

    def __init__(self, config: str | dict):
        """Build the method and read the planner and mask settings.

        @param config  path to the yaml, or the dict itself (see the module docstring).
        """
        cfg = yaml.safe_load(open(config)) if isinstance(config, str) else dict(config)
        self.cam = cfg.get("cam")
        method_cfg = cfg["method"]
        method_cfg = dict(yaml.safe_load(open(method_cfg)) if isinstance(method_cfg, str) else method_cfg)
        method_cfg["cam"] = self.cam
        self.method = build_method(method_cfg)
        self.planner = {**PLANNER_DEFAULTS, **(cfg.get("planner") or {})}
        if "mask" in cfg:
            # A mask section (even empty): make the grounding mask
            self.mask = {**MASK_DEFAULTS, **(cfg["mask"] or {})}
        else:
            # No mask section: no grounding mask
            self.mask = None

    def reset(self) -> None:
        """Start a new sequence: the method forgets earlier frames."""
        self.method.reset()

    def __call__(self, frame: Frame, targets: list[str], goal: int | None = None,
                 start=None) -> PerceptionOutput:
        """Run on the next frame.

        @param frame    the frame (in order after the previous call, or after reset()).
        @param targets  target phrases, e.g. ["water bottle", "red cup"].
        @param goal     index into targets: the target the path goes to; None = no path.
        @param start    (3,) world, metres, where the path begins; None = frame.robot.eef_pos.
        @return         PerceptionOutput.
        """
        cam = self.cam or next(iter(frame.cameras))
        view = frame.cameras[cam]

        # 1. The method
        out = self.method(frame, list(targets))
        res = PerceptionOutput(method_output=out, time_ms={"method": out.time_ms})

        # 2. The path to the goal target
        if goal is not None:
            t0 = time.perf_counter()
            self._plan(res, frame, view, goal, start)
            res.time_ms["planner"] = (time.perf_counter() - t0) * 1000.0

        # 3. The grounding mask
        if self.mask is not None:
            boxes = [o.box2d for o in out.objects if o.target is not None]
            res.mask = grounding_mask(view, boxes, res.path if self.mask["path"] else None,
                                      width_px=self.mask["width_px"])
        return res

    def _plan(self, res: PerceptionOutput, frame: Frame, view, goal: int, start) -> None:
        """Fill res.start, res.goal, res.path and res.status (see the module docstring, step 2)."""
        p = self.planner
        if start is not None:
            # A start given by the caller
            res.start = np.asarray(start, float)
        elif frame.robot is not None:
            # No start given: the end effector
            res.start = np.asarray(frame.robot.eef_pos, float)
        else:
            raise ValueError("this frame has no robot: give a start")

        goal_obj = next((o for o in res.method_output.objects if o.target == goal), None)
        if goal_obj is None:
            # The goal target was not found on this frame
            res.status = "goal not found"
            return
        if goal_obj.center is None:
            # Found, but without a 3D center (no depth for it)
            res.status = "goal has no 3D center"
            return
        res.goal = np.asarray(goal_obj.center, float)

        # Obstacles: the depth points nearer than max_depth, without the goal target's own pixels
        depth = res.method_output.depth if res.method_output.depth is not None else view.depth
        H, W = depth.shape
        goal_px = goal_obj.mask if goal_obj.mask is not None else box_to_mask(goal_obj.box2d, (H, W))
        near = np.isfinite(depth) & (depth > 0) & (depth < p["max_depth"])
        obstacles = depth_to_points(depth, view.K, view.E, near & ~goal_px)

        # Grid around the obstacles, the start and the goal, then the path
        every = np.vstack([obstacles, res.start, res.goal])
        lo, hi = every.min(axis=0) - p["margin"], every.max(axis=0) + p["margin"]
        res.grid = voxel_grid(obstacles, lo, hi, voxel=p["voxel"], clearance=p["clearance"],
                              inflation_radius=p["inflation_radius"], cost_scaling=p["cost_scaling"],
                              inflation_weight=p["inflation_weight"])
        res.path = plan_path(res.grid, res.start, res.goal)
        res.status = "ok" if res.path is not None else "no path"
