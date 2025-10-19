from __future__ import annotations

from typing import Any, List, Tuple

import numpy as np

from sf3_agent.domain import Det


def _round_xyxy(box: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(round(x1)),
        int(round(y1)),
        int(round(x2)),
        int(round(y2)),
    )


class MockDetector:
    def __init__(self, cfg: Any = None):
        self.cfg = cfg

    def infer(self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float) -> List[Det]:
        h, w = frame_bgr.shape[:2]
        # Deterministic boxes driven by frame size + index to keep tests stable.
        x1_f, y1_f = 0.10 * w, 0.50 * h
        x2_f, y2_f = 0.30 * w, 0.90 * h
        shift = (frame_idx % 7) * 0.003 * w
        x1_p, y1_p = 0.60 * w + shift, 0.55 * h
        x2_p, y2_p = 0.66 * w + shift, 0.65 * h

        raw: List[Tuple[str, Tuple[float, float, float, float], float]] = [
            ("fighter", (x1_f, y1_f, x2_f, y2_f), 0.95),
            ("projectile", (x1_p, y1_p, x2_p, y2_p), 0.88),
        ]

        dets: List[Det] = []
        for cls_name, box, conf in raw:
            if cls_name not in {"fighter", "projectile"}:
                continue
            dets.append(
                Det(
                    id=None,
                    cls=cls_name,
                    xyxy=_round_xyxy(box),
                    conf=float(conf),
                )
            )

        return dets
