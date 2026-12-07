"""Perception methods: each turns (Frame, targets) into a MethodOutput.

    method = build_method({"method": "ultralytics", "weights": "yoloe-11s-seg.pt", "conf": 0.05})

Methods are imported only when chosen, so choosing one never needs another one's dependencies.
"""
import importlib

METHODS = {
    "oracle": "perception_bench.methods.oracle:Oracle",
    "ultralytics": "perception_bench.methods.ultralytics:UltralyticsMethod",
    "wilddet3d": "perception_bench.methods.wilddet3d:WildDet3DMethod",
    "cotracker": "perception_bench.methods.cotracker:CoTrackerMethod",
    "temporal_filter": "perception_bench.methods.temporal_filter:TemporalFilter",
}


def build_method(cfg: dict):
    """cfg = {"method": <name in METHODS>, **arguments for that method's __init__}."""
    cfg = dict(cfg)
    name = cfg.pop("method")
    module, cls = METHODS[name].split(":")
    return getattr(importlib.import_module(module), cls)(**cfg)
