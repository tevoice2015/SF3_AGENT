# sf3_agent/runtime/detector/registry.py
from __future__ import annotations
from typing import Any, Optional


def _get(cfg: Any, key: str, default=None):
    # admite dataclass/objeto o dict
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return default


def build_detector(detector_settings: Any):
    backend = str(_get(detector_settings, "backend", "mock")).lower()

    if backend == "mock":
        from .backends.mock import MockDetector

        return MockDetector(detector_settings)

    if backend in ("yolov8", "yolo", "ultralytics"):
        try:
            from .backends.yolov8 import YoloV8Detector
        except ImportError as e:
            raise RuntimeError(
                "Backend 'yolov8' requiere 'ultralytics' instalado (pip install ultralytics)"
            ) from e
        return YoloV8Detector(detector_settings)

    raise ValueError(f"Unknown detector backend: {backend}")


def build_detector_backend(
    *,
    backend: str,
    model_path: Optional[str] = None,
    img_size: int = 384,
    conf: float = 0.35,
    iou: float = 0.45,
    max_det: int = 64,
    device: Optional[str] = None,
    cuda_device: int = 0,
    half: bool = False,
) -> Any:
    backend_norm = backend.lower()
    settings: dict[str, Any] = {"backend": backend_norm}

    if backend_norm in ("yolov8", "yolo", "ultralytics"):
        weights = model_path
        if not weights:
            raise ValueError("detector.model_path requerido para backend yolov8")
        effective_device = device
        if effective_device is None:
            effective_device = (
                f"cuda:{cuda_device}" if cuda_device is not None else "cuda:0"
            )
        settings.update(
            {
                "weights": weights,
                "imgsz": int(img_size),
                "conf": float(conf),
                "iou": float(iou),
                "max_det": int(max_det),
                "device": effective_device,
                "half": bool(half),
            }
        )
    else:
        settings.update(
            {
                "imgsz": int(img_size),
                "conf": float(conf),
                "iou": float(iou),
                "max_det": int(max_det),
            }
        )

    return build_detector(settings)
