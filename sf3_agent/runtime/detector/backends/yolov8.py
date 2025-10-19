from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from sf3_agent.domain import Det
from sf3_agent.runtime.detector.preprocess.letterbox import letterbox
from sf3_agent.runtime.detector.postprocess.mapping import model_to_frame_xyxy

try:
    from ultralytics import YOLO
except (ImportError, ModuleNotFoundError):
    YOLO = None

_ID_TO_CLASS = {0: "fighter", 1: "projectile"}


def _round_xyxy(box: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(round(float(x1))),
        int(round(float(y1))),
        int(round(float(x2))),
        int(round(float(y2))),
    )


class YoloV8Detector:
    def __init__(self, cfg: Any):
        if YOLO is None:
            raise RuntimeError(
                "Ultralytics YOLO is not installed (pip install ultralytics)"
            )

        get = (
            (lambda k, d=None: getattr(cfg, k, d))
            if not isinstance(cfg, dict)
            else (lambda k, d=None: cfg.get(k, d))
        )

        self.weights = get("weights")
        if not self.weights:
            raise ValueError("detector.weights is required for the yolov8 backend")

        self.device = get("device", "cpu")
        self.half = bool(get("half", False))
        self.imgsz = int(get("imgsz", 384))
        self.conf = float(get("conf", 0.35))
        self.iou = float(get("iou", 0.45))
        self.max_det = int(get("max_det", 50))

        self.fuse = bool(get("fuse", False))
        self.warmup = int(get("warmup", 0))

        self.model = YOLO(self.weights)

        if self.fuse and hasattr(self.model, "fuse"):
            try:
                self.model.fuse()
            except Exception:
                # Fuse is an optional optimisation; ignore failures.
                pass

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
                    break

    def infer(self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float) -> List[Det]:
        img_lb, meta = letterbox(frame_bgr, self.imgsz)
        img_rgb = img_lb[:, :, ::-1]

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

        dets: List[Det] = []

        if results and len(results) > 0:
            r = results[0]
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

            xyxy_frame = model_to_frame_xyxy(xyxy_model, meta)

            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy_frame, confs, cls_ids):
                name = _ID_TO_CLASS.get(int(cls_id))
                if name not in ("fighter", "projectile"):
                    continue

                if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                    continue

                box = (float(x1), float(y1), float(x2), float(y2))
                dets.append(
                    Det(
                        id=None,
                        cls=name,
                        xyxy=_round_xyxy(box),
                        conf=float(conf),
                    )
                )

        return dets
