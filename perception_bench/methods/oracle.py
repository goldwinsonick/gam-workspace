"""Oracle: answers every target with the ground truth.

Not a real method. It checks the plumbing: drawn on a frame it must cover the ground truth exactly,
and every metric must come out perfect (IoU 1, error 0). If not, the bug is in the metric or viz code.
"""
from __future__ import annotations

from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.geometry import depth_to_points
from perception_bench.methods.base import Method
from perception_bench.targets import match_ground_truth


class Oracle(Method):
    name = "oracle"

    def __init__(self, cam: str | None = None):
        self.cam = cam                              # None: the frame's first camera

    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        gt = match_ground_truth(frame, targets)     # the oracle may look at the answer; real methods may not
        cam = frame.camera_name(self.cam)
        view = frame.cameras[cam]
        objects = []
        for i, phrase in enumerate(targets):
            name = gt.get(i)
            if name is None:
                continue
            obj = frame.objects[name]
            mask = frame.mask(name, cam)
            box = frame.box2d(name, cam)
            if box is None:                         # not visible in this camera: nothing to report
                continue
            objects.append(ObjectEstimate(
                target=i, name=phrase, score=1.0,
                box2d=box, mask=mask, center=obj.pos.copy(),
                points=depth_to_points(view.depth, view.K, view.E, mask),
            ))
        return MethodOutput(objects=objects)
