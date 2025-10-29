from __future__ import annotations
from typing import Optional, List
import numpy as np
from .types import BBox, AppearanceModel


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _extract_upper_torso_roi(frame: np.ndarray, bbox: BBox) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    x1 = int(_clip(bbox.x1, 0, W - 1))
    y1 = int(_clip(bbox.y1, 0, H - 1))
    x2 = int(_clip(bbox.x2, 0, W - 1))
    y2 = int(_clip(bbox.y2, 0, H - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    w = x2 - x1
    h = y2 - y1
    ux1 = x1 + int(0.2 * w)
    ux2 = x1 + int(0.8 * w)
    uy1 = y1 + int(0.15 * h)
    uy2 = y1 + int(0.55 * h)
    ux1 = int(_clip(ux1, 0, W - 1))
    ux2 = int(_clip(ux2, 0, W - 1))
    uy1 = int(_clip(uy1, 0, H - 1))
    uy2 = int(_clip(uy2, 0, H - 1))
    if ux2 <= ux1 or uy2 <= uy1:
        return None
    roi = frame[uy1:uy2, ux1:ux2]
    if roi.size == 0:
        return None
    return roi


def _rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    mx = np.max(img, axis=-1)
    mn = np.min(img, axis=-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    mask = diff != 0
    rmask = (mx == r) & mask
    gmask = (mx == g) & mask
    bmask = (mx == b) & mask
    h[rmask] = (60 * ((g[rmask] - b[rmask]) / diff[rmask]) + 360) % 360
    h[gmask] = (60 * ((b[gmask] - r[gmask]) / diff[gmask]) + 120) % 360
    h[bmask] = (60 * ((r[bmask] - g[bmask]) / diff[bmask]) + 240) % 360
    s = np.zeros_like(mx)
    s[mx != 0] = diff[mx != 0] / mx[mx != 0]
    v = mx
    hsv = np.stack([h / 360.0, s, v], axis=-1)
    return hsv


def hsv_histogram(roi: np.ndarray, bins: int = 16) -> List[float]:
    img = roi.astype(np.float32) / 255.0
    hsv = _rgb_to_hsv(img)
    H = hsv[..., 0].ravel()
    S = hsv[..., 1].ravel()
    hist2d, _, _ = np.histogram2d(
        H, S, bins=bins, range=[[0, 1], [0, 1]], density=False
    )
    hist = hist2d.ravel().astype(np.float32)
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist.tolist()


def bhattacharyya_distance(p: List[float], q: List[float]) -> float:
    p_arr = np.asarray(p, dtype=np.float32)
    q_arr = np.asarray(q, dtype=np.float32)
    bc = np.sum(np.sqrt(p_arr * q_arr))
    bc = float(np.clip(bc, 1e-6, 1.0))
    return float(np.sqrt(1.0 - bc))


def ema_update(
    model: AppearanceModel, hist: List[float], tau: float
) -> AppearanceModel:
    if model.hist is None:
        model.hist = hist
        model.decay = float(np.exp(-1.0 / max(1e-3, tau)))
        return model
    decay = float(np.exp(-1.0 / max(1e-3, tau)))
    p = np.asarray(model.hist, dtype=np.float32)
    q = np.asarray(hist, dtype=np.float32)
    model.hist = (decay * p + (1.0 - decay) * q).tolist()
    model.decay = decay
    return model
