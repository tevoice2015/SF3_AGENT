from __future__ import annotations
from .types import ABFilterState, BBox
import math


def iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = a.area() + b.area() - inter
    return inter / ua if ua > 0 else 0.0


def ab_predict(s: ABFilterState) -> None:
    if not s.init:
        return
    s.cx += s.vx
    s.cy += s.vy


def ab_update(s: ABFilterState, meas: BBox, alpha: float, beta: float) -> ABFilterState:
    mcx, mcy = meas.cx(), meas.cy()
    if not s.init:
        s.cx, s.cy = mcx, mcy
        s.w, s.h = meas.w(), meas.h()
        s.vx = s.vy = 0.0
        s.init = True
        return s
    ex = mcx - s.cx
    ey = mcy - s.cy
    s.cx += alpha * ex
    s.cy += alpha * ey
    s.vx += beta * ex
    s.vy += beta * ey
    s.w = (0.9 * s.w) + (0.1 * meas.w())
    s.h = (0.9 * s.h) + (0.1 * meas.h())
    return s


def pred_bbox(s: ABFilterState) -> BBox:
    return BBox(
        x1=s.cx - s.w * 0.5,
        y1=s.cy - s.h * 0.5,
        x2=s.cx + s.w * 0.5,
        y2=s.cy + s.h * 0.5,
    )


def motion_cost(pred: BBox, det: BBox) -> float:
    dx = pred.cx() - det.cx()
    dy = pred.cy() - det.cy()
    diag = max(1.0, math.hypot(pred.w(), pred.h()))
    d = math.hypot(dx, dy) / diag
    d = min(1.0, d)
    c = 1.0 - iou(pred, det)
    return 0.6 * d + 0.4 * c
