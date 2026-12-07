"""TemporalFilter around another method: steadies its output over time (jitter, outliers, missed detections).

    method = TemporalFilter(wrapped="configs/methods/yoloe_26_cotracker.yaml")
    for frame in frames:                       # in order; method.reset() starts a new sequence
        out = method(frame, ["cup", "water bottle"])

In : frames in order, the target phrases.
Out: the wrapped method's MethodOutput; its objects = one per target the filter remembers, extras["observed"]
     True = from this frame's detection, False = held from an earlier frame.

Per frame, per target t:
    no detection:
        never seen                        -> nothing
        missing max_missed frames already -> forget it
        otherwise                         -> _keep_last    hold the last output
    detection:
        first time seen                   -> _first_frame  remember it as is
        _is_outlier (jumped too far):
            max_in_a_row or fewer so far  -> _keep_last    ignore it
            more                          -> _first_frame  it really moved: start again from it
        otherwise                         -> _filter       One Euro filter on box2d, center, size

Filtered: box2d, center, size. Taken from the latest accepted detection as is: R, mask, points, name, score, extras.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import yaml

from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.methods.base import Method
from perception_bench.metrics import iou_2d

FILTERED = ("box2d", "center", "size")


class TemporalFilter(Method):
    name = "temporal_filter"

    def __init__(self, wrapped: str | dict, outlier: dict | None = None, one_euro: dict | None = None,
                 max_missed: int = 10, cam: str | None = None):
        """Build the wrapped method.

        @param wrapped     the method to filter: path to its yaml, or the dict itself. Its cam is replaced by `cam`.
        @param outlier     {min_iou, max_jump_m, max_in_a_row}, see _is_outlier; left-out keys use the defaults.
        @param one_euro    {min_cutoff, beta, d_cutoff, rate}, see OneEuro; left-out keys use the defaults.
        @param max_missed  frames in a row without an accepted detection before a target is dropped.
        @param cam         camera of the frame; None = the frame's first camera. Given to the wrapped method.
        """
        from perception_bench.methods import build_method
        cfg = dict(yaml.safe_load(open(wrapped)) if isinstance(wrapped, str) else wrapped)
        cfg["cam"] = cam
        self.wrapped = build_method(cfg)
        self.outlier = {"min_iou": 0.2, "max_jump_m": 0.15, "max_in_a_row": 3, **(outlier or {})}
        self.one_euro = {"min_cutoff": 1.0, "beta": 0.0, "d_cutoff": 1.0, "rate": 30.0, **(one_euro or {})}
        self.max_missed = max_missed
        self.name = f"temporal_filter:{self.wrapped.name}"
        self.reset()

    def reset(self) -> None:
        """Start a new sequence: the wrapped method is reset, the filter forgets every target."""
        self.wrapped.reset()
        self._targets = None                      # targets of the current sequence
        self._state = {}                          # target index -> _Target

    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        """One frame of the sequence (frames must come in order).

        @param frame    the frame, given to the wrapped method.
        @param targets  target phrases; a change starts over (the filter forgets every target).
        @return         the wrapped method's MethodOutput, objects = the targets the filter remembers.
        """
        # 0. New targets: start over
        if targets != self._targets:
            self.reset()
            self._targets = list(targets)

        # 1. The wrapped method runs on the frame
        out = self.wrapped(frame, targets)
        found = {o.target: o for o in out.objects if o.target is not None}

        # 2. Each target: is there a detection? If yes, can it be trusted?
        objects = []
        for t in range(len(targets)):
            obs = found.get(t)
            if obs is None:
                # No detection / missing frames
                if t not in self._state:
                    obj = None
                elif self._state[t].missed < self.max_missed:
                    obj = self._keep_last(t)
                else:
                    del self._state[t]
                    obj = None
            else:
                # Detection exist
                if t not in self._state:
                    obj = self._first_frame(t, obs)
                elif self._is_outlier(t, obs):
                    # Its an outlier
                    self._state[t].outliers += 1
                    if self._state[t].outliers <= self.outlier["max_in_a_row"]:
                        # Only a few jumps in a row: ignore it, hold the last output
                        obj = self._keep_last(t)
                    else:
                        # Too many jumps in a row: it really moved, start again from this detection
                        obj = self._first_frame(t, obs)
                else:
                    obj = self._filter(t, obs)
            if obj is not None:
                objects.append(obj)

        # 3. Output
        out.objects = objects
        return out

    # ---- per-target steps ----------------------------------------------------------------------
    def _keep_last(self, t: int) -> ObjectEstimate:
        """No accepted detection this frame: hold the last output, count the frame as missed.

        @param t  target index (has a state).
        @return   the last output (extras["observed"] = False).
        """
        s = self._state[t]
        s.missed += 1
        return _with(s.last, observed=False)

    def _first_frame(self, t: int, obs: ObjectEstimate) -> ObjectEstimate:
        """Remember the target from this detection alone (first time seen, or starting again after a jump).

        @param t    target index.
        @param obs  this frame's detection of t.
        @return     the detection unchanged (extras["observed"] = True).
        """
        filters = {k: OneEuro(getattr(obs, k), **self.one_euro) for k in FILTERED if getattr(obs, k) is not None}
        self._state[t] = _Target(last=_with(obs, observed=True), filters=filters)
        return self._state[t].last

    def _is_outlier(self, t: int, obs: ObjectEstimate) -> bool:
        """Did the detection jump too far from the target's last output?

        @param t    target index (has a state).
        @param obs  this frame's detection of t.
        @return     True if box2d IoU < min_iou, or the 3D centre moved > max_jump_m (each checked only when both have it).
        """
        last = self._state[t].last
        if obs.box2d is not None and last.box2d is not None and iou_2d(obs.box2d, last.box2d) < self.outlier["min_iou"]:
            return True
        if obs.center is not None and last.center is not None and \
                np.linalg.norm(obs.center - last.center) > self.outlier["max_jump_m"]:
            return True
        return False

    def _filter(self, t: int, obs: ObjectEstimate) -> ObjectEstimate:
        """A trusted detection: One Euro filter on box2d, center, size; everything else taken from obs.

        @param t    target index (has a state).
        @param obs  this frame's detection of t.
        @return     obs with filtered box2d, center, size (extras["observed"] = True).
        """
        s = self._state[t]
        dt_frames = s.missed + 1                       # frames since the last accepted detection
        values = {}
        for k in FILTERED:
            x = getattr(obs, k)
            if x is None:
                continue
            if k not in s.filters:                     # a value this detection has and earlier ones did not
                s.filters[k] = OneEuro(x, **self.one_euro)
                values[k] = x
            else:
                values[k] = s.filters[k](x, dt_frames)
        s.last = _with(dataclasses.replace(obs, **values), observed=True)
        s.missed, s.outliers = 0, 0
        return s.last


@dataclasses.dataclass
class _Target:
    """What the filter remembers about one target."""
    last     : ObjectEstimate                 # the last output
    filters  : dict                           # value name ("box2d", ...) -> OneEuro
    missed   : int = 0                        # frames in a row without an accepted detection
    outliers : int = 0                        # outliers in a row


class OneEuro:
    """One Euro filter (Casiez, Roussel, Vogel, CHI 2012) on an array, element by element.

    Low-pass filter whose cutoff rises with speed: smooth when still, little lag when moving.
    """

    def __init__(self, x: np.ndarray, min_cutoff: float, beta: float, d_cutoff: float, rate: float):
        """@param x           first value.
        @param min_cutoff  Hz; cutoff when still. Lower = smoother, more lag.
        @param beta        how fast the cutoff rises with speed. Higher = less lag when moving.
        @param d_cutoff    Hz; cutoff of the speed estimate.
        @param rate        frames per second (a Frame has no timestamp).
        """
        self.min_cutoff, self.beta, self.d_cutoff, self.rate = min_cutoff, beta, d_cutoff, rate
        self.x = np.asarray(x, dtype=float)
        self.dx = np.zeros_like(self.x)

    def __call__(self, x: np.ndarray, dt_frames: int = 1) -> np.ndarray:
        """@param x          new value.
        @param dt_frames  frames since the previous value.
        @return           filtered value.
        """
        x = np.asarray(x, dtype=float)
        dt = dt_frames / self.rate
        dx = (x - self.x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = _alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


def _alpha(cutoff, dt):
    """Smoothing factor of a first-order low-pass filter with this cutoff (Hz) and time step (s)."""
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _with(o: ObjectEstimate, observed: bool) -> ObjectEstimate:
    """A copy of o with extras["observed"] set."""
    return dataclasses.replace(o, extras={**o.extras, "observed": observed})
