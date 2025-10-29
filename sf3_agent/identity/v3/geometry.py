from __future__ import annotations
from .types import BBox
import math


def geometry_cost(prev: BBox, cur: BBox) -> float:
    px, py = prev.cx(), prev.cy()
    cx, cy = cur.cx(), cur.cy()
    dx = cx - px
    dy = cy - py
    diag = max(1.0, math.hypot(prev.w(), prev.h()))
    d = math.hypot(dx, dy) / diag
    return float(min(1.0, 0.5 * d))
