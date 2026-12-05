"""Ultralytics detectors (YOLOE, YOLO-World, SAM 3, plain YOLO) as one method, chosen by the weights file.

    method = UltralyticsMethod("yoloe-11s-seg.pt", depth="sensor")
    out = method(frame, ["alphabet soup", "basket"])

- YOLOE / YOLO-World / SAM 3 are open-vocabulary: the target phrases become the classes ("alphabet soup").
  SAM 3 (weights file name contains "sam3") is gated on Hugging Face: the file must already exist,
  it is never downloaded here. quantize=16 (fp16) roughly halves its GPU memory.
- Prompt-free YOLOE (weights file name contains "-pf", e.g. yoloe-11l-seg-pf.pt) segments everything it
  knows from its own fixed vocabulary (~4.5k names), with no prompt. Targets may be empty.
- Plain YOLO (e.g. YOLO26-seg) and prompt-free YOLOE use their own class names: a target is found
  only if its phrase is exactly one of them.
- Each target gets the highest-scoring detection of its phrase. Two targets with the same phrase
  ("moka pot" twice) get the two best, different detections. All detections go to trace["detections"].
- depth: None (default) = 2D only: masks and boxes, no 3D. Otherwise a DepthEstimator config, and each
  mask (or box, for models without masks) + that depth -> 3D points, center, size (geometry.lift_mask):
  "sensor" (the frame's own depth) or e.g. {"mode": "da3", "weights": "weights/DA3METRIC-LARGE"}.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from perception_bench.depth import DepthEstimator
from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.geometry import box_to_mask, lift_mask
from perception_bench.methods.base import Method


class UltralyticsMethod(Method):
    name = "ultralytics"

    def __init__(self, weights: str = "yoloe-11s-seg.pt", conf: float = 0.05, device: str | None = None,
                 cam: str = "agentview", depth: str | dict | None = None,
                 erode_px: int = 2, depth_band: float = 0.10, quantize: int | None = None):
        import ultralytics
        w = Path(weights).name.lower()
        if "sam3" in w:
            if not Path(weights).exists():
                raise FileNotFoundError(f"SAM 3 weights {weights!r} not found (gated on Hugging Face; download them first)")
            from ultralytics.models.sam import SAM3SemanticPredictor
            overrides = dict(model=str(weights), task="segment", mode="predict", conf=conf,
                             save=False, verbose=False)
            if quantize is not None:
                overrides["quantize"] = quantize
            if device is not None:
                overrides["device"] = device
            self.kind, self.model = "sam3", SAM3SemanticPredictor(overrides=overrides)
        elif "yoloe" in w:
            self.kind = "yoloe_pf" if "-pf" in w else "yoloe"
            self.model = ultralytics.YOLOE(weights)
        elif "world" in w:
            self.kind, self.model = "yoloworld", ultralytics.YOLOWorld(weights)
        else:
            self.kind, self.model = "closed", ultralytics.YOLO(weights)
        self.name = f"ultralytics:{weights}"
        self.conf, self.device, self.cam = conf, device, cam
        self.extra = {} if quantize is None else {"quantize": quantize}   # precision, e.g. 16 = fp16
        if depth is None:
            self.depth = None
        else:
            self.depth = DepthEstimator(**({"mode": depth} if isinstance(depth, str) else dict(depth)))
        self.erode_px, self.depth_band = erode_px, depth_band
        self._classes = None                       # phrases currently set as classes

    # ---- classes ------------------------------------------------------------------------------
    def _set_classes(self, phrases: list[str]) -> list[str]:
        """Make the model look for these phrases; returns the class names in index order."""
        if self.kind in ("closed", "yoloe_pf"):     # own fixed vocabulary
            return list(self.model.names.values())
        if self.kind == "sam3":                    # SAM 3 gets the phrases with every call (estimate)
            return list(phrases)
        if phrases != self._classes:               # the text encoder is slow-ish: only when phrases change
            if self.kind == "yoloe":
                try:
                    self.model.set_classes(phrases, self.model.get_text_pe(phrases))   # older Ultralytics API
                except (AttributeError, TypeError):
                    self.model.set_classes(phrases)
            else:
                self.model.set_classes(phrases)
            self._classes = list(phrases)
        return list(phrases)

    # ---- estimate -----------------------------------------------------------------------------
    def estimate(self, frame: Frame, targets: list[str]) -> MethodOutput:
        view = frame.cameras[self.cam]
        phrases = list(dict.fromkeys(targets))                         # unique, in order
        class_names = self._set_classes(phrases)

        bgr = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR)                # Ultralytics expects BGR arrays
        if self.kind == "sam3":
            r = self.model(source=bgr, text=phrases)[0]                # class ids follow the phrase order
        else:
            r = self.model.predict(bgr, conf=self.conf, device=self.device, retina_masks=True,
                                   verbose=False, **self.extra)[0]
        boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        scores = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else None   # (N, H, W)

        depth = self.depth(frame, self.cam) if self.depth is not None else None
        detections = []
        for i in range(len(boxes)):
            est = ObjectEstimate(name=class_names[cls[i]], score=float(scores[i]),
                                 box2d=boxes[i].astype(np.float32),
                                 mask=masks[i] if masks is not None else None,
                                 extras={"class_id": int(cls[i])})
            if depth is not None:
                m = est.mask if est.mask is not None else box_to_mask(est.box2d, depth.shape)
                obj3d = lift_mask(m, depth, view.K, view.E, erode_px=self.erode_px, depth_band=self.depth_band)
                if obj3d is not None:
                    est.center, est.size, est.R, est.points = obj3d["center"], obj3d["size"], obj3d["R"], obj3d["points"]
            detections.append(est)

        # each target: the best detection of its phrase not already taken by an earlier target
        objects, taken = [], set()
        for t, phrase in enumerate(targets):
            cands = sorted((i for i, d in enumerate(detections) if d.name == phrase and i not in taken),
                           key=lambda i: -detections[i].score)
            if cands:
                taken.add(cands[0])
                objects.append(ObjectEstimate(**{**detections[cands[0]].__dict__, "target": t}))
        return MethodOutput(objects=objects, depth=depth, trace={"detections": detections})
