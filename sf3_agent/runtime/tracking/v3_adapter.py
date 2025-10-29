# sf3_agent/runtime/tracking/v3_adapter.py
from __future__ import annotations
from typing import Any, Mapping, Optional, Sequence, Tuple
import numpy as np

from sf3_agent.state import (
    Det,
    TrackingSnapshot,
)  # ajusta si tu tipo real está en domain/state
from sf3_agent.identity.v3 import make_v3_backend, IdentityV3Config
from sf3_agent.identity.v3.types import DetectionLite, BBox

BBoxXYXY = Tuple[int, int, int, int]


def _to_lite(d: Det) -> DetectionLite:
    # Asume que Det tiene .x1,.y1,.x2,.y2 (xyxy). Ajusta si usas otra forma.
    return DetectionLite(
        bbox=BBox(float(d.x1), float(d.y1), float(d.x2), float(d.y2)),
        conf=getattr(d, "conf", 1.0),
        label=getattr(d, "label", "fighter"),
    )


class IdentityTrackerV3Adapter:

    def __init__(self, cfg: IdentityV3Config | None = None):
        self._impl = make_v3_backend(cfg or IdentityV3Config())
        print("[identity] using V3 impl:", type(self._impl).__name__)
        self._frame_rgb: Optional[np.ndarray] = None
        self._last_trace: dict[str, Any] = {}
        self._bb_p1: Optional[BBoxXYXY] = None
        self._bb_p2: Optional[BBoxXYXY] = None
        self._inited: bool = False
        self._palette_locked: bool = (
            False  # V3 no usa “palette lock” real; lo dejamos false
        )

    def set_frame(self, frame_bgr: np.ndarray) -> None:
        # V3 espera RGB; convertimos rápido si viene en BGR
        if frame_bgr is None:
            self._frame_rgb = None
            return
        self._frame_rgb = frame_bgr[..., ::-1]  # BGR->RGB por inversión de canales

    def update_tracking(
        self,
        frame_index: int,
        fighters: Sequence[Det],
        projectiles: Sequence[Det] | None = None,
    ) -> None:
        if fighters is None or len(fighters) < 2:
            return
        # Ordenamos por X para tener A=izquierda, B=derecha (convención estable)
        fighters_sorted = sorted(fighters, key=lambda d: (d.x1 + d.x2) * 0.5)
        detA = _to_lite(fighters_sorted[0])
        detB = _to_lite(fighters_sorted[1])

        # Si tienes un gate de pantalla negra, pásalo aquí. Por ahora False.
        out = self._impl.assign(
            frame_idx=frame_index,
            detA=detA,
            detB=detB,
            frame_rgb=self._frame_rgb,
            round_black_active=False,
        )
        p1 = out.assign["P1"].bbox
        p2 = out.assign["P2"].bbox
        self._bb_p1 = (int(p1.x1), int(p1.y1), int(p1.x2), int(p1.y2))
        self._bb_p2 = (int(p2.x1), int(p2.y1), int(p2.x2), int(p2.y2))
        self._last_trace = {
            "frame_idx": out.trace.frame_idx,
            "E0": out.trace.E0,
            "E1": out.trace.E1,
            "margin": out.trace.margin,
            "lambda": out.trace.lambda_used,
            "crossup": out.trace.crossup_detected,
            "sideprior": out.trace.sideprior_active,
            "freeze": out.trace.freeze_active,
            "degrade": out.trace.degrade_applied,
            "decision": out.trace.decision,
        }
        self._inited = True

    def get_snapshot(self) -> TrackingSnapshot:
        # Devuelve el snapshot que espera tu loop. Ajusta si tu TrackingSnapshot tiene más campos.
        return TrackingSnapshot(
            bb_p1=self._bb_p1,
            bb_p2=self._bb_p2,
            last_trace=self._last_trace,
        )

    @property
    def last_trace(self) -> Mapping[str, Any]:
        return self._last_trace

    @property
    def bb_p1(self) -> Optional[BBoxXYXY]:
        return self._bb_p1

    @property
    def bb_p2(self) -> Optional[BBoxXYXY]:
        return self._bb_p2

    @property
    def inited(self) -> bool:
        return self._inited

    @property
    def palette_locked(self) -> bool:
        return self._palette_locked
