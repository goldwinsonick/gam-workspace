"""Intel RealSense (D400 series) as a frame source: live frames, and recording them to .npz.

    with RealSense() as cam:                      # colour + depth aligned to colour, 640x480 @ 30 fps
        fr = cam.read()                           # -> Frame, camera "color"
    record(cam, "data/perception_bench/realsense/desk/take_01", seconds=10)   # -> take_01/00000.npz, ...

- The colour camera is the world frame: its E is identity (there is no robot base to refer to).
- depth: metres, aligned to the colour image; 0 = no reading (holes stay 0, nothing is filled).
- ir=True adds camera "infra1": the left infrared image (as 3 grey channels) with the raw depth,
  which is measured in that camera, its own K, and E = where it sits relative to the colour camera.
- No ground truth: seg is None and objects is empty.
Needs the pyrealsense2 package (Intel librealsense).
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from perception_bench.frame import CameraView, Frame, save_frame

CAM = "color"


def _K(intr) -> np.ndarray:
    return np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], np.float64)


def _E(ext) -> np.ndarray:
    """librealsense extrinsics (rotation column-major) -> (3, 4) [R | t]."""
    R = np.asarray(ext.rotation, np.float64).reshape(3, 3).T
    t = np.asarray(ext.translation, np.float64)
    return np.concatenate([R, t[:, None]], axis=1)


class RealSense:
    def __init__(self, width: int = 640, height: int = 480, fps: int = 30, serial: str | None = None,
                 ir: bool = False, warmup: int = 30):
        """warmup: frames thrown away at the start, while auto-exposure settles."""
        import pyrealsense2 as rs
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        if ir:
            cfg.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)

        self.pipe = rs.pipeline()
        profile = self.pipe.start(cfg)
        dev = profile.get_device()
        self.name = dev.get_info(rs.camera_info.name)
        self.serial = dev.get_info(rs.camera_info.serial_number)
        self.depth_scale = dev.first_depth_sensor().get_depth_scale()      # metres per depth unit
        self.align = rs.align(rs.stream.color)                             # depth -> colour pixels

        color = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.K = _K(color.get_intrinsics())
        self.ir = ir
        if ir:
            infra = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
            self.K_ir = _K(infra.get_intrinsics())
            self.E_ir = _E(color.get_extrinsics_to(infra))                 # colour (world) -> infra1
        self.index = 0
        for _ in range(warmup):
            self.pipe.wait_for_frames()

    def read(self, instruction: str = "") -> Frame:
        frames = self.pipe.wait_for_frames()
        aligned = self.align.process(frames)
        rgb = np.asanyarray(aligned.get_color_frame().get_data()).copy()
        depth = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
        cams = {CAM: CameraView(rgb=rgb, depth=depth, K=self.K.copy(), E=np.eye(3, 4))}
        if self.ir:
            gray = np.asanyarray(frames.get_infrared_frame(1).get_data())
            raw = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * self.depth_scale
            cams["infra1"] = CameraView(rgb=np.repeat(gray[..., None], 3, axis=2), depth=raw,
                                        K=self.K_ir.copy(), E=self.E_ir.copy())
        source = {"camera": self.name, "serial": self.serial, "step": self.index,
                  "timestamp_ms": float(frames.get_timestamp())}
        self.index += 1
        return Frame(instruction=instruction, cameras=cams, source=source)

    def close(self) -> None:
        self.pipe.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def record(cam: RealSense, take_dir, seconds: float | None = None, n: int | None = None, every: int = 1,
           instruction: str = "") -> int:
    """Record one take: every `every`-th frame as take_dir/00000.npz, 00001.npz, ... until `seconds`
    have passed or `n` frames are saved (give at least one). Returns the number of frames saved.
    (Compressing a frame takes tens of ms, so at 30 fps saving every frame may drop frames.)"""
    take_dir = Path(take_dir)
    t0, k, i = time.time(), 0, 0
    while (seconds is None or time.time() - t0 < seconds) and (n is None or i < n):
        fr = cam.read(instruction)
        if k % every == 0:
            fr.source.update(take=take_dir.name, camera_index=fr.source["step"], step=i)
            save_frame(fr, take_dir / f"{i:05d}.npz")
            i += 1
        k += 1
    return i
