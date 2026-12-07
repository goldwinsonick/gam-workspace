"""CoTracker3 around another method: find the targets with the detector, then follow them with tracked points.

    method = CoTrackerMethod(detector="configs/methods/yoloe_26.yaml")
    for frame in frames:                       # in order; method.reset() starts a new sequence
        out = method(frame, ["cup", "water bottle"])

In : frames in order, the target phrases.
Out: MethodOutput, objects = the targets found this frame.
     Every tracked point, whether or not its target was found, once tracking has started:
       trace["points"] (P,2) pixels (x, y), trace["point_target"] (P,) target index of each point,
       trace["point_visible"] (P,) bool (CoTracker: visibility x confidence > 0.6).
     trace["state"] = the state this frame ran in: "detection" or "tracking".

Two states, one for all targets:
  detection_state  the detector runs on the frame. If it found at least one target: points are put inside each
                   found target's detection, CoTracker starts on them, and the next frame is in tracking_state.
                   The objects are the detector's own (box, mask, 3D if the detector has depth), with their points.
  tracking_state   CoTracker moves the points (it runs only every window_len // 2 frames), the detector runs on
                   the frame, then one of two policies decides which detection is each target:
                     CoTracker just ran (points are for this frame) -> `association`:
                       most_points_inside    each target takes the detection of its phrase that holds most of
                                             its points (none holds any = not found).
                     CoTracker did not run (points are older)       -> `stale_association`:
                       nearest_previous_box  each target takes the detection of its phrase whose box centre is
                                             nearest its box of the previous frame, within max_distance_px
                                             (not found on the previous frame, or none near = not found).
                   The objects are the detector's own detections, with their points.
  reset(), or a change of targets -> detection_state.
Not decided yet: when tracking_state goes back to detection_state.
A target the detector misses on the frame that leaves detection_state gets no points.
"""
from __future__ import annotations

import numpy as np
import yaml

from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.methods.base import Method


class CoTrackerMethod(Method):
    name = "cotracker"

    def __init__(self, detector: str | dict, association: str = "most_points_inside",
                 stale_association: str = "nearest_previous_box", max_distance_px: float = 100.0,
                 weights: str = "weights/scaled_online.pth", points_per_object: int = 1,
                 window_len: int = 16, cam: str | None = None, device: str = "cuda"):
        """Build the detector and CoTracker.

        @param detector           a method config: path to its yaml, or the dict itself. Its cam is replaced by `cam`.
        @param association        tracking_state, on frames CoTracker ran: most_points_inside (see the module docstring).
        @param stale_association  tracking_state, on frames CoTracker did not run: nearest_previous_box.
        @param max_distance_px    nearest_previous_box: farther than this (pixels, centre to centre) = not found.
        @param weights            CoTracker3 online checkpoint (.pth).
        @param points_per_object  points per target: 1 = the box centre (GAM); more = sampled inside the mask (or box).
        @param window_len         CoTracker online window in frames (see OnlinePointTracker).
        @param cam                camera of the frame to use; None = the frame's first camera. Also given to the detector.
        @param device             torch device for CoTracker.
        """
        from perception_bench.methods import build_method
        if association not in ("most_points_inside",):
            raise ValueError(f"association must be most_points_inside, got {association!r}")
        if stale_association not in ("nearest_previous_box",):
            raise ValueError(f"stale_association must be nearest_previous_box, got {stale_association!r}")
        self.association, self.stale_association = association, stale_association
        self.max_distance_px = max_distance_px
        cfg = dict(yaml.safe_load(open(detector)) if isinstance(detector, str) else detector)
        cfg["cam"] = cam
        self.detector = build_method(cfg)
        self.tracker = OnlinePointTracker(weights, window_len, device)
        self.name = f"cotracker:{self.detector.name}"
        self.n_points, self.cam = points_per_object, cam
        self.reset()

    def reset(self) -> None:
        """Start a new sequence: the detector is reset, the state goes back to detection_state, no points."""
        self.detector.reset()
        self.state = "detection"                  # "detection" | "tracking"
        self._targets = None                      # targets of the current sequence
        self._owner = np.zeros(0, int)            # (P,) target index of each tracked point
        self._previous_box = {}                   # target index -> its box2d on the previous frame

    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        """One frame of the sequence (frames must come in order).

        @param frame    the frame; only cameras[cam].rgb is read here (the detector reads what it needs).
        @param targets  target phrases, e.g. ["cup", "cup", "water bottle"]; a change starts over in detection_state.
        @return         MethodOutput: the detector's output, objects = the targets found this frame;
                        trace["points"] / ["point_target"] / ["point_visible"] = every tracked point (see the
                        module docstring); trace["state"] = "detection" | "tracking".
        """
        # 1. Input: one camera of the frame
        rgb = frame.cameras[frame.camera_name(self.cam)].rgb

        # 2. New targets: start over in detection_state
        if targets != self._targets:
            self.reset()
            self._targets = list(targets)

        # 3. Run the current state
        if self.state == "detection":
            return self._detection_state(frame, rgb, targets)
        return self._tracking_state(frame, rgb, targets)

    # ---- the two states ----------------------------------------------------------------------
    def _detection_state(self, frame: Frame, rgb: np.ndarray, targets: list[str]) -> MethodOutput:
        """Detector on this frame. If it found any target: points inside each found target, CoTracker starts,
        the next frame runs tracking_state.

        @param frame    the frame, given to the detector.
        @param rgb      (H, W, 3) uint8, the camera image CoTracker starts on.
        @param targets  target phrases, given to the detector.
        @return         the detector's MethodOutput; trace["points"] / ["point_target"] / ["point_visible"] if
                        tracking starts; trace["state"] = "detection".
        """
        out = self.detector(frame, targets)
        if out.objects:
            pts, owner = [], []
            for o in out.objects:
                p = self._seed_points(o)
                pts += p
                owner += [o.target] * len(p)
            self._owner = np.array(owner, int)
            self.tracker.start(rgb, np.array(pts, np.float32).reshape(-1, 2))
            self.state = "tracking"
            self._previous_box = {o.target: o.box2d for o in out.objects}
            self._put_points(out)
        out.trace["state"] = "detection"
        return out

    def _tracking_state(self, frame: Frame, rgb: np.ndarray, targets: list[str]) -> MethodOutput:
        """CoTracker moves the points, the detector runs, then `association` (CoTracker just ran) or
        `stale_association` (it did not) finds each target among the detector's detections.

        @param frame    the frame, given to the detector.
        @param rgb      (H, W, 3) uint8, the camera image CoTracker moves on.
        @param targets  target phrases, given to the detector.
        @return         the detector's MethodOutput with objects = the targets found; trace["points"] /
                        ["point_target"] / ["point_visible"] = every tracked point; trace["state"] = "tracking".
        """
        # 1. CoTracker moves the points (it runs only every window_len // 2 frames)
        pts, _, updated = self.tracker.push(rgb)

        # 2. The detector runs on the frame
        out = self.detector(frame, targets)
        detections = out.trace["detections"]

        # 3. Which detection is each target
        if updated:
            # CoTracker just ran: the points are for this frame
            if self.association == "most_points_inside":
                out.objects = self._most_points_inside(detections, targets, pts)
        else:
            # CoTracker did not run: the points are from an earlier frame
            if self.stale_association == "nearest_previous_box":
                out.objects = self._nearest_previous_box(detections, targets)

        # 4. Remember this frame's boxes, for the next frame CoTracker does not run
        self._previous_box = {o.target: o.box2d for o in out.objects}

        # 5. Output: the targets found, and every tracked point (found target or not)
        self._put_points(out)
        out.trace["state"] = "tracking"
        return out

    # ---- association -------------------------------------------------------------------------
    def _most_points_inside(self, detections: list[ObjectEstimate], targets: list[str],
                            pts: np.ndarray) -> list[ObjectEstimate]:
        """Each target, in order, takes the detection of its phrase holding most of its points; a detection
        goes to one target only. No detection holds any of its points = not found this frame.
        All points count, hidden ones too. Ties go to the detection that comes first.

        @param detections  every detection of this frame (the detector's trace["detections"]).
        @param targets     target phrases.
        @param pts         (P, 2) tracked points, all targets; self._owner says whose each is.
        @return            copies of the chosen detections with .target set, at most one per target.
        """
        objects, taken = [], set()
        for t, phrase in enumerate(targets):
            p = pts[self._owner == t]
            inside = {k: _count_inside(d, p) for k, d in enumerate(detections) if d.name == phrase and k not in taken}
            k = max(inside, key=inside.get, default=None)
            if k is not None and inside[k] > 0:
                taken.add(k)
                objects.append(ObjectEstimate(**{**detections[k].__dict__, "target": t}))
        return objects

    def _nearest_previous_box(self, detections: list[ObjectEstimate], targets: list[str]) -> list[ObjectEstimate]:
        """Each target, in order, takes the detection of its phrase whose box centre is nearest its box centre of
        the previous frame, within max_distance_px; a detection goes to one target only. Not found on the previous
        frame, or no detection near enough = not found this frame. Ties go to the detection that comes first.

        @param detections  every detection of this frame (the detector's trace["detections"]).
        @param targets     target phrases.
        @return            copies of the chosen detections with .target set, at most one per target.
        """
        objects, taken = [], set()
        for t, phrase in enumerate(targets):
            if t not in self._previous_box:
                continue
            c = _box_center(self._previous_box[t])
            dist = {k: np.linalg.norm(_box_center(d.box2d) - c)
                    for k, d in enumerate(detections) if d.name == phrase and k not in taken}
            k = min(dist, key=dist.get, default=None)
            if k is not None and dist[k] <= self.max_distance_px:
                taken.add(k)
                objects.append(ObjectEstimate(**{**detections[k].__dict__, "target": t}))
        return objects

    # ---- helpers -----------------------------------------------------------------------------
    def _seed_points(self, o: ObjectEstimate) -> list:
        """Points to track for one detection: the box centre, or n points sampled inside its mask (or box).

        @param o  a detection with box2d (and mask, if the detector makes masks).
        @return   list of (x, y) pixels, length points_per_object.
        """
        x0, y0, x1, y1 = o.box2d
        if self.n_points == 1:
            return [((x0 + x1) / 2, (y0 + y1) / 2)]
        rng = np.random.default_rng(0)
        if o.mask is not None and o.mask.any():
            ys, xs = np.nonzero(o.mask)
            k = rng.choice(len(xs), self.n_points, replace=len(xs) < self.n_points)
            return list(zip(xs[k].astype(float), ys[k].astype(float)))
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 4, (y1 - y0) / 4   # central half of the box
        return list(zip(rng.uniform(cx - hw, cx + hw, self.n_points), rng.uniform(cy - hh, cy + hh, self.n_points)))

    def _put_points(self, out: MethodOutput) -> None:
        """Put every tracked point into the output's trace, whether or not its target was found (changes out).

        @param out  the output; gets trace["points"] (P,2), trace["point_target"] (P,), trace["point_visible"] (P,).
        """
        out.trace["points"] = self.tracker.points
        out.trace["point_target"] = self._owner
        out.trace["point_visible"] = self.tracker.visible


def _count_inside(d: ObjectEstimate, p: np.ndarray) -> int:
    """How many points fall on a detection: inside its mask, or inside its box when it has no mask.

    @param d  a detection (mask (H, W) bool, or box2d).
    @param p  (N, 2) points, pixels (x, y); points outside the image are not counted.
    @return   the number of points on the detection.
    """
    if d.mask is not None:
        H, W = d.mask.shape
        xi, yi = p[:, 0].astype(int), p[:, 1].astype(int)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        return int(d.mask[yi[ok], xi[ok]].sum())
    x0, y0, x1, y1 = d.box2d
    return int(((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)).sum())


def _box_center(b: np.ndarray) -> np.ndarray:
    """@param b (4,) box x1, y1, x2, y2.  @return (2,) its centre (x, y)."""
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], float)


class OnlinePointTracker:
    """CoTracker3 online, frame by frame: start(rgb, points) once, then push(rgb) for every following frame.

    points (N,2) pixels (x, y) and visible (N,) bool are updated every `step` = window_len // 2 frames, from
    the last window_len frames, once window_len frames have been seen (the same schedule as GAM's tracker)."""

    def __init__(self, weights: str, window_len: int = 16, device: str = "cuda"):
        """Load CoTracker3 online.

        @param weights     CoTracker3 online checkpoint (.pth).
        @param window_len  frames per window; the points update every window_len // 2 frames.
        @param device      torch device.
        """
        import torch
        from cotracker.predictor import CoTrackerOnlinePredictor
        self.torch, self.device, self.window_len = torch, device, window_len
        self.model = CoTrackerOnlinePredictor(checkpoint=weights, window_len=window_len).to(device).eval()
        self.points, self.visible = np.zeros((0, 2), np.float32), np.zeros(0, bool)

    def start(self, rgb: np.ndarray, points: np.ndarray) -> None:
        """Start tracking from this frame; forgets any earlier video (also the way to reset).

        @param rgb     (H, W, 3) uint8, the first frame.
        @param points  (N, 2) float, pixels (x, y) to track; all start as visible.
        """
        self.points, self.visible = np.asarray(points, np.float32), np.ones(len(points), bool)
        self.frames, self.n = [self._tensor(rgb)], 1
        if len(points):
            q = self.torch.tensor([[0.0, x, y] for x, y in self.points], device=self.device)[None]   # (1,N,3) = frame, x, y
            self.model(video_chunk=self.frames[0][None, None], is_first_step=True, queries=q)

    def push(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """Add the next frame; CoTracker runs when a window is due (every window_len // 2 frames, from frame window_len).

        @param rgb  (H, W, 3) uint8, the next frame.
        @return     points (N, 2) float32 pixels (x, y), visible (N,) bool: new if CoTracker ran, else as before;
                    updated: True if CoTracker ran on this frame.
        """
        self.frames = (self.frames + [self._tensor(rgb)])[-self.window_len:]
        self.n += 1
        m = self.n - self.window_len
        updated = bool(len(self.points)) and m >= 0 and m % self.model.step == 0
        if updated:
            with self.torch.no_grad():
                tracks, vis = self.model(video_chunk=self.torch.stack(self.frames)[None])
            self.points = tracks[0, -1].float().cpu().numpy()       # (N,2) = x, y of the last frame
            self.visible = vis[0, -1].cpu().numpy().astype(bool)    # visibility x confidence > 0.6
        return self.points, self.visible, updated

    def _tensor(self, rgb: np.ndarray):
        """@param rgb (H, W, 3) uint8.  @return (3, H, W) float tensor on the device, values 0..255 (CoTracker's input)."""
        return self.torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float()     # (3,H,W), 0..255
