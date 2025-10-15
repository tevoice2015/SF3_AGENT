from __future__ import annotations
from typing import Any, List, Dict, Tuple
import numpy as np
from sf3_agent.runtime.detector.interfaces import Detector

# Consistente con modelo.names legacy
_CLASS_TO_ID = {"fighter": 0, "projectile": 1}
_ID_TO_CLASS = {v: k for k, v in _CLASS_TO_ID.items()}


def _xyxy_to_xywh_tl(
    x1: float, y1: float, x2: float, y2: float
) -> Tuple[int, int, int, int]:
    w = max(0.0, float(x2) - float(x1))
    h = max(0.0, float(y2) - float(y1))
    x = float(x1)
    y = float(y1)
    # El renderer/tracker prefieren enteros
    return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))


class LegacyVisionProviderAdapter:
    """
    Adapta el detector nuevo (det.v1) al contrato legacy esperado por v8/main_loop/renderer:

      detect(vis)     -> [ ((x,y,w,h), conf), ... ]   # SOLO 'fighter', máx. 2, ints
      detect_all(vis) -> [ {cls, cls_id, conf, bb=(x,y,w,h)}, ... ]  # bb en XYWH TL
    """

    # Evita WARN 'model.names' en v8
    class_names = {"0": "fighter", "1": "projectile"}

    def __init__(self, detector: Detector):
        self.detector = detector

    def _extract_frame_tuple(self, vis: Any):
        # Evitar "or" con ndarrays (truth value ambiguity)
        frame = getattr(vis, "frame_bgr", None)
        if frame is None:
            frame = getattr(vis, "frame", None)
        if frame is None:
            frame = getattr(vis, "bgr", None)
        if frame is None and isinstance(vis, np.ndarray):
            frame = vis
        if frame is None:
            raise ValueError("Legacy adapter: no pude extraer el frame de 'vis'")

        frame_idx = getattr(vis, "frame_idx", None)
        if frame_idx is None:
            frame_idx = getattr(vis, "idx", 0)

        time_ms = getattr(vis, "time_ms", None)
        if time_ms is None:
            time_ms = getattr(vis, "t_ms", None)
        if time_ms is None:
            time_ms = getattr(vis, "timestamp_ms", 0.0)

        return frame, int(frame_idx), float(time_ms)

    # === Contrato legacy para tracker + renderer (fighters, XYWH TL ints) ===
    def detect(self, vis: Any):
        frame, frame_idx, time_ms = self._extract_frame_tuple(vis)
        snap = self.detector.infer(frame, frame_idx, time_ms)

        fighters = [d for d in snap.detections if d.cls == "fighter"]
        fighters.sort(key=lambda d: float(d.conf), reverse=True)
        fighters = fighters[:2]

        out: List[Tuple[Tuple[int, int, int, int], float]] = []
        for d in fighters:
            x, y, w, h = _xyxy_to_xywh_tl(*d.xyxy)
            out.append(((x, y, w, h), float(d.conf)))
        return out

    # === Auxiliar para clases/proyectiles (bb en XYWH TL) ===
    def detect_all(self, vis: Any) -> List[Dict]:
        frame, frame_idx, time_ms = self._extract_frame_tuple(vis)
        snap = self.detector.infer(frame, frame_idx, time_ms)
        out: List[Dict] = []
        for d in snap.detections:
            x, y, w, h = _xyxy_to_xywh_tl(*d.xyxy)
            out.append(
                {
                    "cls": d.cls,
                    "cls_id": _CLASS_TO_ID.get(d.cls, -1),
                    "conf": float(d.conf),
                    "bb": (x, y, w, h),
                }
            )
        return out
