# sf3_agent/runtime/detector/registry.py
from __future__ import annotations
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


def _get(cfg: Any, key: str, default=None):
    # admite dataclass/objeto o dict
    if hasattr(cfg, key):
        return getattr(cfg, key)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return default


def build_detector(detector_settings: Any):
    backend = str(_get(detector_settings, "backend", "mock")).lower()

    if backend == "torch":
        backend = "yolov8"

    if backend == "mock":
        from .backends.mock import MockDetector

        return MockDetector(detector_settings)

    if backend == "tensorrt":
        try:
            from .backends.trt_backend import TRTDetector
        except ImportError as e:
            logger.warning(
                "TensorRT backend requiere 'ultralytics' instalado; usando fallback torch (%s)",
                e,
            )
            backend = "yolov8"
        else:
            try:
                return TRTDetector(detector_settings)
            except Exception as exc:  # pragma: no cover - fallback safety
                logger.warning(
                    "TensorRT backend no disponible (%s); usando fallback torch",
                    exc,
                )
                backend = "yolov8"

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
    weights: Optional[str] = None,
    img_size: int = 384,
    imgsz: Optional[int] = None,
    conf: float = 0.35,
    conf_thr: Optional[float] = None,
    iou: float = 0.45,
    iou_thr: Optional[float] = None,
    max_det: int = 64,
    classes: Optional[list[int]] = None,
    device: Optional[str] = None,
    cuda_device: int = 0,
    trt_workspace_gb: Optional[int] = None,
    half: bool = False,
) -> Any:
    backend_norm = backend.lower()
    settings: dict[str, Any] = {
        "backend": backend_norm,
        "max_det": int(max_det),
    }

    if imgsz is None:
        imgsz = img_size
    if conf_thr is not None:
        conf = conf_thr
    if iou_thr is not None:
        iou = iou_thr
    weights = weights or model_path

    if classes is not None:
        settings["classes"] = list(classes)
    if trt_workspace_gb is not None:
        settings["trt_workspace_gb"] = int(trt_workspace_gb)

    if backend_norm in ("yolov8", "yolo", "ultralytics", "torch"):
        if not weights:
            raise ValueError("detector.weights/model_path requerido para backend torch")
        effective_device = device
        if effective_device is None:
            effective_device = (
                f"cuda:{cuda_device}" if cuda_device is not None else "cuda:0"
            )
        settings.update(
            {
                "weights": weights,
                "imgsz": int(imgsz),
                "conf": float(conf),
                "iou": float(iou),
                "device": effective_device,
                "half": bool(half),
            }
        )
    elif backend_norm == "tensorrt":
        if not weights:
            raise ValueError("detector.weights requerido para backend tensorrt")
        device_hint = device
        if isinstance(device_hint, int):
            device_hint = f"cuda:{device_hint}"
        elif device_hint is None:
            device_hint = f"cuda:{cuda_device}"
        settings.update(
            {
                "weights": weights,
                "imgsz": int(imgsz),
                "conf": float(conf),
                "iou": float(iou),
                "device": device_hint,
            }
        )
    else:
        settings.update(
            {
                "imgsz": int(imgsz),
                "conf": float(conf),
                "iou": float(iou),
            }
        )

    return build_detector(settings)
