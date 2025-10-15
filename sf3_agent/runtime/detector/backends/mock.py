from __future__ import annotations
import numpy as np
from typing import Any
from sf3_agent.domain.contracts import Detection, DetectionSnapshot


class MockDetector:
    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def infer(
        self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float
    ) -> DetectionSnapshot:
        h, w = frame_bgr.shape[:2]
        # Cajas deterministas basadas en (w,h) + frame_idx para evitar aleatoriedad
        # Fighter: box lateral izquierda; Projectile: pequeña caja moviéndose
        x1_f, y1_f = 0.10 * w, 0.50 * h
        x2_f, y2_f = 0.30 * w, 0.90 * h
        # pequeño desplazamiento horizontal por frame_idx (cíclico)
        shift = (frame_idx % 7) * 0.003 * w
        x1_p, y1_p = 0.60 * w + shift, 0.55 * h
        x2_p, y2_p = 0.66 * w + shift, 0.65 * h

        dets = []
        for cls, (x1, y1, x2, y2), conf in [
            ("fighter", (x1_f, y1_f, x2_f, y2_f), 0.95),
            ("projectile", (x1_p, y1_p, x2_p, y2_p), 0.88),
        ]:
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            ww = (x2 - x1) / w
            hh = (y2 - y1) / h
            dets.append(
                Detection(
                    cls=cls,
                    conf=float(conf),
                    xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    cxcywh_norm=(float(cx), float(cy), float(ww), float(hh)),
                )
            )
        return DetectionSnapshot(
            frame_idx=int(frame_idx),
            time_ms=float(time_ms),
            image_size=(int(w), int(h)),
            detections=tuple(dets),
        )
