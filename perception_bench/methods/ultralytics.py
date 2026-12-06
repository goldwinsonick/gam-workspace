"""Ultralytics detectors (YOLOE, prompt-free YOLOE, YOLO-World, SAM 3, plain YOLO) as one method.

    method = UltralyticsMethod("yoloe-11s-seg.pt", predict={"conf": 0.05})
    out = method(frame, ["alphabet soup", "basket"])

In : one camera's rgb (+ depth, if `depth` is set) and the target phrases.
Out: out.objects = the chosen detection per target (target index set);
     out.trace["detections"] = every detection (target None); out.depth = the depth used, or None.
The model type comes from the weights file name: "sam3", "yoloe" (+ "-pf" = prompt-free), "world",
anything else = plain YOLO with its own fixed class names.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perception_bench.depth import DepthEstimator
from perception_bench.frame import CameraView, Frame, MethodOutput, ObjectEstimate
from perception_bench.geometry import box_to_mask, lift_mask
from perception_bench.methods.base import Method


class UltralyticsMethod(Method):
    name = "ultralytics"

    def __init__(self, weights: str = "yoloe-11s-seg.pt",
                 predict: dict | None = None,     # Ultralytics predict settings, unchanged (conf, imgsz, iou, max_det, quantize, ...)
                 tracker: str | None = None,      # None = frames independent; else an Ultralytics tracker yaml (not SAM 3)
                 cam: str | None = None,          # None = the frame's first camera
                 depth: str | dict | None = None, # None = 2D only; "sensor" or a DepthEstimator config dict
                 erode_px: int = 2, depth_band: float = 0.10):   # passed to geometry.lift_mask
        import ultralytics
        self.predict = dict(predict or {})
        w = Path(weights).name.lower()
        if "sam3" in w:
            if not Path(weights).exists():       # gated on Hugging Face: never downloaded here
                raise FileNotFoundError(f"SAM 3 weights {weights!r} not found (gated on Hugging Face; download them first)")
            if tracker is not None:
                raise ValueError("Ultralytics trackers do not work with SAM 3; leave out tracker")
            from ultralytics.models.sam import SAM3SemanticPredictor
            overrides = dict(model=str(weights), task="segment", mode="predict", save=False, verbose=False)
            self.kind, self.model = "sam3", SAM3SemanticPredictor(overrides={**overrides, **self.predict})
        elif "yoloe" in w:
            self.kind = "yoloe_pf" if "-pf" in w else "yoloe"
            self.model = ultralytics.YOLOE(weights)
        elif "world" in w:
            self.kind, self.model = "yoloworld", ultralytics.YOLOWorld(weights)
        else:
            self.kind, self.model = "closed", ultralytics.YOLO(weights)
        self.name = f"ultralytics:{weights}"
        self.cam = cam
        self.tracker = tracker
        if depth is None:
            self.depth = None
        else:
            self.depth = DepthEstimator(**({"mode": depth} if isinstance(depth, str) else dict(depth)))
        self.erode_px, self.depth_band = erode_px, depth_band
        self._classes = None                       # phrases currently set as classes
        self.reset()

    def reset(self) -> None:
        self._persist = False                      # next track() call starts new tracks
        self._targets = None                       # targets of the current sequence
        self._target_track = {}                    # target index -> track id it follows

    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        # 1. Pick one camera inside Frame.
        cam = frame.camera_name(self.cam)
        view = frame.cameras[cam]

        # 2. Target / Classes to track.
        phrases = list(dict.fromkeys(targets))      # unique, in order
        class_names = self._set_classes(phrases)    # class id -> name

        # 3. Create 2D Detections from RGB Image
        boxes, scores, cls, track_ids, masks = self._read(self._run(view.rgb, phrases))

        # 4. Get Depth and Estimate 3D Box
        depth = self.depth(frame, cam) if self.depth is not None else None

        # 5. Create output (Object Estimate) for every detection.
        detections = []
        for i in range(len(boxes)):
            extras = {"class_id": int(cls[i])}
            if track_ids is not None:
                extras["track_id"] = int(track_ids[i])
            est = ObjectEstimate(name=class_names[cls[i]], score=float(scores[i]), box2d=boxes[i],
                                 mask=masks[i] if masks is not None else None, extras=extras)

            if depth is not None:
                self._add_3d(est, depth, view)
            detections.append(est)

        # 6. Choose one detection per target (copies with .target set)
        objects = self._pick_targets(detections, targets)

        # 7. Output: chosen objects, the depth used, and every detection in trace
        return MethodOutput(objects=objects, depth=depth, trace={"detections": detections})

    # ---- steps used by estimate, in the order it calls them ------------------------------------

    def _set_classes(self, phrases: list[str]) -> list[str]:
        """Make the model look for these phrases; returns the class names, indexed by class id."""
        if self.kind in ("closed", "yoloe_pf"):    # own fixed vocabulary
            return list(self.model.names.values())
        if self.kind == "sam3":                    # SAM 3 gets the phrases with every call (_run)
            return list(phrases)
        if phrases != self._classes:               # the text encoder is slow-ish: only when phrases change
            self.model.set_classes(phrases)
            self._classes = list(phrases)
        return list(phrases)

    def _run(self, rgb: np.ndarray, phrases: list[str]):
        """One Ultralytics call on one image -> its Results object."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)                     # Ultralytics expects BGR arrays
        if self.kind == "sam3":
            return self.model(source=bgr, text=phrases)[0]             # class ids follow the phrase order
        args = {"retina_masks": True, "verbose": False, **self.predict}
        if self.tracker is None:
            return self.model.predict(bgr, **args)[0]
        r = self.model.track(bgr, persist=self._persist, tracker=self.tracker, **args)[0]
        self._persist = True
        return r

    @staticmethod
    def _read(r):
        """Results -> numpy: boxes (N,4) xyxy float32, scores (N,), class ids (N,),
        track ids (N,) or None (no tracker), masks (N,H,W) bool or None (no masks)."""
        if r.boxes is None:
            return np.zeros((0, 4), np.float32), np.zeros(0), np.zeros(0, int), None, None
        b = r.boxes
        track_ids = b.id.cpu().numpy().astype(int) if b.id is not None else None
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else None
        return (b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy(),
                b.cls.cpu().numpy().astype(int), track_ids, masks)

    def _add_3d(self, est: ObjectEstimate, depth: np.ndarray, view: CameraView) -> None:
        """Fill est's 3D fields (points, center, size, R) from its mask (or box) + depth; unchanged if
        too few depth points."""
        m = est.mask if est.mask is not None else box_to_mask(est.box2d, depth.shape)
        obj3d = lift_mask(m, depth, view.K, view.E, erode_px=self.erode_px, depth_band=self.depth_band)
        if obj3d is not None:
            est.center, est.size, est.R, est.points = obj3d["center"], obj3d["size"], obj3d["R"], obj3d["points"]

    def _pick_targets(self, detections: list[ObjectEstimate], targets: list[str]) -> list[ObjectEstimate]:
        """One detection per target, as copies with .target set. A target that follows a track keeps it
        while it is seen; the others take the highest-scoring detection of their phrase not already taken."""
        if targets != self._targets:
            self._targets, self._target_track = list(targets), {}
        chosen, taken = {}, set()
        for t, tid in self._target_track.items():
            i = next((i for i, d in enumerate(detections) if d.extras.get("track_id") == tid), None)
            if i is not None and detections[i].name == targets[t]:
                chosen[t] = i
                taken.add(i)
        for t, phrase in enumerate(targets):
            if t in chosen:
                continue
            cands = sorted((i for i, d in enumerate(detections) if d.name == phrase and i not in taken),
                           key=lambda i: -detections[i].score)
            if cands:
                chosen[t] = cands[0]
                taken.add(cands[0])
                if "track_id" in detections[cands[0]].extras:
                    self._target_track[t] = detections[cands[0]].extras["track_id"]
        return [ObjectEstimate(**{**detections[i].__dict__, "target": t}) for t, i in sorted(chosen.items())]
