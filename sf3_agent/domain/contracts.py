# sf3_agent/domain/contracts.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Literal
import math


# === Helpers ===================================================================


def _rf(x: float, nd: int = 4) -> float:
    """
    Round float to 'nd' decimals and return as float (stable for JSON/goldens).
    Evita colas binarios tipo 38.400000000000006 en serialización.
    """
    try:
        xv = float(x)
    except Exception:
        return x  # no float; lo devolvemos tal cual
    if math.isfinite(xv):
        return float(f"{xv:.{nd}f}")
    return xv


# === Detection (det.v1) ========================================================

DetectionClass = Literal["fighter", "projectile"]


@dataclass(frozen=True)
class Detection:
    """
    Una detección en coordenadas del frame (píxeles) + centro/ancho/alto normalizado.
    """

    cls: DetectionClass
    conf: float
    xyxy: Tuple[float, float, float, float]  # (x1,y1,x2,y2) en píxeles
    cxcywh_norm: Tuple[float, float, float, float]  # (cx,cy,w,h) en [0..1]

    # -- Serde --
    def to_dict(self, nd: int = 4) -> dict:
        x1, y1, x2, y2 = self.xyxy
        cx, cy, w, h = self.cxcywh_norm
        return {
            "cls": self.cls,
            "conf": _rf(
                self.conf, nd
            ),  # redondear conf también (puedes quitar _rf si no lo deseas)
            "xyxy": [_rf(x1, nd), _rf(y1, nd), _rf(x2, nd), _rf(y2, nd)],
            "cxcywh_norm": [_rf(cx, nd), _rf(cy, nd), _rf(w, nd), _rf(h, nd)],
        }

    @staticmethod
    def from_dict(d: dict) -> "Detection":
        # Acepta lista o tupla para xyxy / cxcywh_norm
        xyxy = d.get("xyxy", (0, 0, 0, 0))
        cxcywh = d.get("cxcywh_norm", (0, 0, 0, 0))
        return Detection(
            cls=str(d["cls"]),
            conf=float(d["conf"]),
            xyxy=(
                float(xyxy[0]),
                float(xyxy[1]),
                float(xyxy[2]),
                float(xyxy[3]),
            ),
            cxcywh_norm=(
                float(cxcywh[0]),
                float(cxcywh[1]),
                float(cxcywh[2]),
                float(cxcywh[3]),
            ),
        )


@dataclass(frozen=True)
class DetectionSnapshot:
    """
    Snapshot inmutable de detecciones para un frame.
    """

    SCHEMA: Literal["det.v1"] = "det.v1"
    frame_idx: int = 0
    time_ms: float = 0.0
    image_size: Tuple[int, int] = (0, 0)  # (W,H) del frame
    detections: Tuple[Detection, ...] = tuple()  # inmutable

    # -- Serde --
    def to_dict(self, nd: int = 4) -> dict:
        # Nota: dejamos image_size como tupla para mantener compat con tu salida previa;
        # si vas a JSON, caerá como lista automáticamente.
        return {
            "schema": self.SCHEMA,  # clave en minúsculas
            "frame_idx": int(self.frame_idx),
            "time_ms": _rf(self.time_ms, nd),  # opcional: redondear timestamp
            "image_size": (int(self.image_size[0]), int(self.image_size[1])),
            "detections": [det.to_dict(nd=nd) for det in self.detections],
        }

    @staticmethod
    def from_dict(d: dict) -> "DetectionSnapshot":
        schema = d.get("schema") or d.get("SCHEMA") or "det.v1"
        img_sz = d.get("image_size", (0, 0))
        dets = d.get("detections", []) or []
        return DetectionSnapshot(
            SCHEMA=str(schema),  # conserva el valor entrante (por compat)
            frame_idx=int(d.get("frame_idx", 0)),
            time_ms=float(d.get("time_ms", 0.0)),
            image_size=(int(img_sz[0]), int(img_sz[1])),
            detections=tuple(Detection.from_dict(x) for x in dets),
        )


__all__ = [
    "Detection",
    "DetectionSnapshot",
    "DetectionClass",
]
