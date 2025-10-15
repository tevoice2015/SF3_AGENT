# sf3_agent/runtime/detector/backends/yolov8.py
from __future__ import annotations

# import time
from typing import Any, List
import numpy as np

from sf3_agent.domain.contracts import Detection, DetectionSnapshot
from sf3_agent.runtime.detector.preprocess.letterbox import letterbox
from sf3_agent.runtime.detector.postprocess.mapping import model_to_frame_xyxy

try:
    from ultralytics import YOLO
except (ImportError, ModuleNotFoundError):
    YOLO = None  # permitir import sin ultralytics instalado para CI

_ID_TO_CLASS = {0: "fighter", 1: "projectile"}


class YoloV8Detector:
    def __init__(self, cfg: Any):
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics YOLO no está instalado (pip install ultralytics)"
            )

        # Leer config (acepta dataclass/objeto o dict)
        get = (
            (lambda k, d=None: getattr(cfg, k, d))
            if not isinstance(cfg, dict)
            else (lambda k, d=None: cfg.get(k, d))
        )

        self.weights = get("weights")
        if not self.weights:
            raise ValueError("detector.weights requerido para yolov8")

        self.device = get("device", "cpu")
        self.half = bool(get("half", False))
        self.imgsz = int(get("imgsz", 384))
        self.conf = float(get("conf", 0.35))
        self.iou = float(get("iou", 0.45))
        self.max_det = int(get("max_det", 50))

        # NUEVO: honrar fuse y warmup desde settings
        self.fuse = bool(get("fuse", False))
        self.warmup = int(get("warmup", 0))

        # Cargar modelo
        self.model = YOLO(self.weights)

        # Opcional: fusionar capas (Conv+BN) si el backend lo soporta
        if self.fuse and hasattr(self.model, "fuse"):
            try:
                # Algunos modelos de Ultralytics exponen fuse(); si no, se ignora
                self.model.fuse()
            except Exception:
                pass  # no interrumpir por optimización fallida

        # Warmup opcional: N inferencias silenciosas sobre un dummy frame imgsz×imgsz
        if self.warmup > 0:
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            for _ in range(self.warmup):
                try:
                    _ = self.model.predict(
                        dummy,
                        imgsz=self.imgsz,
                        conf=self.conf,
                        iou=self.iou,
                        max_det=self.max_det,
                        device=self.device,
                        half=self.half,
                        verbose=False,
                    )
                except Exception:
                    break  # si algo falla en warmup, no romper el runtime

    def infer(
        self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float
    ) -> DetectionSnapshot:
        H, W = frame_bgr.shape[:2]

        # pre
        img_lb, meta = letterbox(frame_bgr, self.imgsz)
        img_rgb = img_lb[:, :, ::-1]  # BGR->RGB

        # infer
        # t0 = time.perf_counter()
        results = self.model.predict(
            img_rgb,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        # det_ms = (time.perf_counter() - t0) * 1000.0

        # post → det.v1
        dets: List[Detection] = []
        if results and len(results) > 0:
            r = results[0]
            # Ultralytics: r.boxes.xyxy (Nx4), r.boxes.conf (N), r.boxes.cls (N)
            xyxy_model = (
                r.boxes.xyxy.cpu().numpy()
                if hasattr(r.boxes.xyxy, "cpu")
                else np.asarray(r.boxes.xyxy)
            )
            confs = (
                r.boxes.conf.cpu().numpy()
                if hasattr(r.boxes.conf, "cpu")
                else np.asarray(r.boxes.conf)
            )
            cls_ids = (
                r.boxes.cls.cpu().numpy().astype(int)
                if hasattr(r.boxes.cls, "cpu")
                else np.asarray(r.boxes.cls, dtype=int)
            )

            # map a coords del frame original
            xyxy_frame = model_to_frame_xyxy(xyxy_model, meta)  # Nx4

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_frame, confs, cls_ids):
                name = _ID_TO_CLASS.get(int(cls_id), None)
                if name is None:
                    continue

                # descartar cajas degeneradas tras el mapeo/clip (ancho o alto < 1 px)
                if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                    continue

                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                cx = (x1 + x2) / 2.0 / W
                cy = (y1 + y2) / 2.0 / H
                ww = w / W
                hh = h / H

                dets.append(
                    Detection(
                        cls=name,
                        conf=float(conf),
                        xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        cxcywh_norm=(float(cx), float(cy), float(ww), float(hh)),
                    )
                )

        snap = DetectionSnapshot(
            frame_idx=int(frame_idx),
            time_ms=float(time_ms),
            image_size=(int(W), int(H)),
            detections=tuple(dets),
        )

        # Telemetría (si tienes un sink central, emítelo aquí)
        # telemetry.emit("detector", {
        #   "backend": "yolov8", "imgsz": self.imgsz,
        #   "conf": self.conf, "iou": self.iou,
        #   "n_raw": int(len(results[0].boxes) if results else 0),
        #   "n_after_nms": len(dets), "det_ms": det_ms,
        #   "weights": os.path.basename(self.weights),
        # })

        return snap
