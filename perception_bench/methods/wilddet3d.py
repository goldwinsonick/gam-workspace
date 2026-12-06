"""WildDet3D (SAM 3 detector + LingBot-Depth) as a method: phrases or points in, 2D + 3D boxes out.

    method = WildDet3DMethod("weights/wilddet3d_general_v1.pt", box_whl_perm=[1, 2, 0])
    out = method(frame, ["cup", "water bottle"])                              # text prompts
    out = method.estimate(frame, ["cup", "water bottle"], points=[[(320, 240)], None])   # point prompts

In : one camera's rgb + K (+ its depth, if depth="sensor"), and the target phrases,
     or points: one list of (x, y) pixels per target (None = no prompt for that target).
Out: out.objects = the chosen detection per target (target index set); out.trace["detections"] = every
     detection (target None, extras["prompt"] = which prompt found it); out.depth = WildDet3D's predicted depth.
     3D: center (3,) world, size (3,) full extents, R (3,3) world; no mask.
Needs the wilddet3d package (Grounded-Action-Model/third_party/wilddet3d, installed with Grounded-Action-Model).
"""
from __future__ import annotations

import cv2
import numpy as np

from perception_bench.frame import Frame, MethodOutput, ObjectEstimate
from perception_bench.methods.base import Method

INPUT = 1008                                            # WildDet3D input resolution (square)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)      # ImageNet normalisation
STD = np.array([0.229, 0.224, 0.225], np.float32)


class WildDet3DMethod(Method):
    name = "wilddet3d"

    def __init__(self, weights: str,
                 box_whl_perm: list[int],         # order of the box extents: [1, 2, 0] general weights, [0, 1, 2] LIBERO / RoboTwin
                 cam: str | None = None,          # None = the frame's first camera
                 depth: str | None = None,        # None = WildDet3D predicts depth itself; "sensor" = the frame's depth is fed in
                 point_prompt: str = "visual",    # WildDet3D mode for point prompts: visual (GAM's choice), geometric, "visual: cup", ...
                 build: dict | None = None,       # passed unchanged to wilddet3d.inference.build_model (score_threshold, nms, iou_threshold, ...)
                 bf16: bool = False,              # run under bfloat16 autocast (GAM: ~40% faster, boxes within ~1 px)
                 device: str = "cuda"):
        import torch
        from wilddet3d.inference import build_model
        if depth not in (None, "sensor"):
            raise ValueError(f"depth must be None or 'sensor', got {depth!r}")
        self.torch, self.device = torch, device
        self.model = build_model(checkpoint=weights, skip_pretrained=True, device=device,
                                 use_depth_input_test=(depth == "sensor"), **(build or {}))
        self._load_weights(weights)
        self.name = f"wilddet3d:{weights}"
        self.perm = list(box_whl_perm)
        self.cam, self.depth, self.point_prompt, self.bf16 = cam, depth, point_prompt, bf16

    def _load_weights(self, weights: str) -> None:
        """Load the checkpoint again, as GAM does: build_model renames keys ("model." removed anywhere in
        the name) and loads with strict=False, which can skip weights without an error. Checked on one
        3D-head weight."""
        sd = self.torch.load(weights, map_location="cpu", weights_only=False, mmap=True)
        sd = sd.get("model") or sd.get("state_dict") or sd
        self.model.wilddet3d.load_state_dict(sd, strict=False)
        k = next(k for k in sd if "bbox3d_head" in k and k.endswith("weight"))
        if not self.torch.allclose(self.model.wilddet3d.state_dict()[k].float().cpu(), sd[k].float()):
            raise RuntimeError(f"WildDet3D weights did not load ({k} differs from the checkpoint)")

    def estimate(self, frame: Frame, targets: list[str], points: list | None = None) -> MethodOutput:
        # 1. Input: one camera of the frame
        cam = frame.camera_name(self.cam)
        view = frame.cameras[cam]
        H, W = view.rgb.shape[:2]

        # 2. Prompts: one per unique phrase, or one per target that has points
        if points is None:
            names = list(dict.fromkeys(targets))                      # prompt i looks for names[i]
            prompt = {"input_texts": names}
            prompt_of = [names.index(p) for p in targets]             # target index -> prompt index
        else:
            kept = [t for t, p in enumerate(points) if p]             # targets that have points
            names = [targets[t] for t in kept]
            sx, sy = INPUT / W, INPUT / H                             # points in WildDet3D input pixels, label 1 = this object
            prompt = {"input_points": [[(x * sx, y * sy, 1) for x, y in points[t]] for t in kept],
                      "prompt_text": self.point_prompt}
            prompt_of = [kept.index(t) if t in kept else None for t in range(len(targets))]
        if not names:
            return MethodOutput(objects=[], trace={"detections": []})

        # 3. Run WildDet3D: one copy of the image per prompt (prompt i -> image i, as GAM does)
        boxes, scores, boxes3d, depth = self._run(view, len(names), prompt)

        # 4. One ObjectEstimate per detection, 3D box camera -> world
        detections = []
        for i in range(len(names)):
            for j in range(len(scores[i])):
                center, size, R = self._box3d_to_world(boxes3d[i][j], view.E)
                detections.append(ObjectEstimate(name=names[i], score=float(scores[i][j]), box2d=boxes[i][j],
                                                 center=center, size=size, R=R, extras={"prompt": i}))

        # 5. Choose one detection per target: the best of its prompt not already taken
        objects, taken = [], set()
        for t, i in enumerate(prompt_of):
            cands = [k for k, d in enumerate(detections) if d.extras["prompt"] == i and k not in taken]
            if i is None or not cands:
                continue
            k = max(cands, key=lambda k: detections[k].score)
            taken.add(k)
            objects.append(ObjectEstimate(**{**detections[k].__dict__, "target": t}))

        # 6. Output
        return MethodOutput(objects=objects, depth=depth, trace={"detections": detections})

    # ---- steps used by estimate --------------------------------------------------------------
    def _run(self, view, n: int, prompt: dict):
        """WildDet3D forward on n copies of the image -> per prompt: boxes (M,4) xyxy original pixels,
        scores (M,), boxes3d (M,10) [center cam (3), w h l (3), quaternion wxyz (4)]; predicted depth (H,W) m."""
        torch = self.torch
        H, W = view.rgb.shape[:2]
        img = (cv2.resize(view.rgb, (INPUT, INPUT)).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].to(self.device)
        K = np.diag([INPUT / W, INPUT / H, 1.0]) @ view.K                     # intrinsics of the resized image
        Ks = torch.from_numpy(K.astype(np.float32))[None].to(self.device)
        args = dict(images=x.expand(n, -1, -1, -1), intrinsics=Ks.expand(n, -1, -1),
                    input_hw=[(INPUT, INPUT)] * n, original_hw=[(H, W)] * n, padding=[(0, 0, 0, 0)] * n, **prompt)
        if self.depth == "sensor":
            d = cv2.resize(view.depth.astype(np.float32), (INPUT, INPUT), interpolation=cv2.INTER_NEAREST)
            args["depth_gt"] = torch.from_numpy(d)[None, None].to(self.device).expand(n, -1, -1, -1)
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.bf16):
            out = self.model(**args)
        boxes = [b.float().cpu().numpy() for b in out[0]]
        boxes3d = [b.float().cpu().numpy() for b in out[1]]
        scores = [s.float().cpu().numpy() for s in out[2]]
        depth = None
        if out[6] is not None:
            depth = cv2.resize(out[6][0].squeeze().float().cpu().numpy(), (W, H))
        return boxes, scores, boxes3d, depth

    def _box3d_to_world(self, b: np.ndarray, E: np.ndarray):
        """[center cam, w h l, quaternion wxyz] -> center (3,) world, size (3,) in the box's own axes, R (3,3) world."""
        R_wc = E[:, :3].T                                             # camera -> world rotation
        center = R_wc @ (b[:3] - E[:, 3])
        size = b[3:6][self.perm]
        w, x, y, z = b[6:10] / max(np.linalg.norm(b[6:10]), 1e-9)
        R_cam = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        return center.astype(np.float32), size.astype(np.float32), (R_wc @ R_cam).astype(np.float32)
