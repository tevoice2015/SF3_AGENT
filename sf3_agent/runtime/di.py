from typing import Any, Dict

from .settings.schema import AppSettings
from .clock import Clock
from .detector.registry import build_detector_backend

try:
    from .renderer_debug import DebugRenderer
    from .hud_parser import HSV_METER_RANGES, THRESH_METER_FRACTION
except Exception:  # pragma: no cover
    DebugRenderer = None  # type: ignore
    HSV_METER_RANGES = None  # type: ignore
    THRESH_METER_FRACTION = 0.0  # type: ignore


def build_clock(cfg: AppSettings) -> Clock:
    return Clock(target_fps=cfg.video.fps_target)


def build_input(cfg: AppSettings) -> Dict[str, Any]:
    return {
        "backend": cfg.input.backend,
        "rate_limit": cfg.input.rate_limit_cmds_per_sec,
    }


def build_detector(cfg: AppSettings):
    device = f"cuda:{cfg.device.cuda_device}" if cfg.device.use_cuda else "cpu"
    return build_detector_backend(
        backend=cfg.detector.backend,
        model_path=cfg.detector.model_path,
        img_size=cfg.detector.img_size,
        conf=cfg.detector.conf_thr,
        iou=cfg.detector.iou_thr,
        max_det=cfg.detector.max_det,
        device=device,
        cuda_device=cfg.device.cuda_device,
        half=False,
    )


def build_renderer(cfg: AppSettings):
    if not cfg.renderer.enabled or DebugRenderer is None:
        return None
    return DebugRenderer(HSV_METER_RANGES, THRESH_METER_FRACTION)


REGISTRY_BUILDERS = {
    "clock": build_clock,
    "input": build_input,
    "detector": build_detector,
    "renderer": build_renderer,
}


def build_all(cfg: AppSettings) -> Dict[str, Any]:
    components: Dict[str, Any] = {}
    for name, factory in REGISTRY_BUILDERS.items():
        try:
            components[name] = factory(cfg)
        except Exception:
            components[name] = None
    return components
