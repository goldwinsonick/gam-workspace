"""The method interface.

    out = method(frame, targets)      # targets = ["alphabet soup", "basket"]; MethodOutput, with time_ms measured

Everything inside estimate() is up to the method: one model, or several models and trackers
written as plain code. Only the input and output are fixed.
"""
from __future__ import annotations

import time

from perception_bench.frame import Frame, MethodOutput


class Method:
    name = "method"

    def reset(self) -> None:
        """A new sequence starts (e.g. a new demo): forget any state kept between frames."""

    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        raise NotImplementedError

    def __call__(self, frame: Frame, targets: list[str]) -> MethodOutput:
        t0 = time.perf_counter()
        out = self.estimate(frame, targets)
        out.time_ms = (time.perf_counter() - t0) * 1000.0
        return out
