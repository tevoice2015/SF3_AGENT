# runtime/hud_utils.py
"""
Utilitarios compartidos para HUD y telemetría.

Incluye:
- mask_union_hsv: une múltiples rangos HSV en una sola máscara binaria.
- hp_drop_recent: caída reciente de HP en una ventana de frames.
- mtr_gain_recent: ganancia reciente de meter en una ventana de frames.

Estas funciones son deliberadamente "simples" y sin dependencias
del resto del runtime, para poder usarlas tanto en legacy como en el
runtime modular moderno.
"""

from typing import Iterable, Tuple, List
import numpy as np
import cv2
from collections import deque

HSVRange = Tuple[np.ndarray, np.ndarray]  # (lo, hi) como np.uint8


def mask_union_hsv(hsv_img: np.ndarray, ranges: Iterable[HSVRange]) -> np.ndarray:
    """
    Une varios rangos HSV (lo/hi) en una sola máscara binaria (uint8 {0,255}).
    No modifica el input. Si no hay rangos, devuelve una máscara de ceros.
    """
    if hsv_img is None or hsv_img.size == 0:
        return np.zeros((1, 1), np.uint8)
    m = None
    for lo, hi in ranges:
        mi = cv2.inRange(hsv_img, lo, hi)
        m = mi if m is None else cv2.bitwise_or(m, mi)
    if m is None:
        m = np.zeros(hsv_img.shape[:2], np.uint8)
    return m


def hp_drop_recent(hist: List[Tuple[float, float]], window_frames: int = 10) -> float:
    """
    Hist: lista [(ts, hp%), ...]. Devuelve caída reciente (máx(prev) - actual)
    dentro de 'window_frames' muestras (frames).
    """
    if len(hist) < 2:
        return 0.0
    k = min(window_frames + 1, len(hist))
    window = hist[-k:]
    prev_max = max(v for _, v in window[:-1]) if len(window) >= 2 else window[0][1]
    current = window[-1][1]
    drop = prev_max - current
    return max(0.0, float(drop))


def mtr_gain_recent(hist: List[Tuple[float, float]], window_frames: int = 10) -> float:
    """
    Hist: lista [(ts, meter%), ...]. Devuelve la ganancia reciente
    (actual - min(prev)) dentro de 'window_frames' muestras (frames).
    """
    if len(hist) < 2:
        return 0.0
    k = min(window_frames + 1, len(hist))
    window = hist[-k:]
    prev_min = min(v for _, v in window[:-1]) if len(window) >= 2 else window[0][1]
    current = window[-1][1]
    gain = current - prev_min
    return max(0.0, float(gain))


class LocalMeterStabilizer:
    """Suaviza el % del meter y tolera blanks momentáneos en la barra."""

    def __init__(
        self, window: int = 7, blank_grace: int = 6, min_cols_frac: float = 0.06
    ):
        self.hist = deque(maxlen=window)
        self.last_valid = 0.0
        self.blank = 0
        self.blank_grace = blank_grace
        self.min_cols_frac = min_cols_frac

    def update(self, value: float, presence: Tuple[int, int, int]) -> float:
        onpx, cols_full, w = presence
        min_cols = max(3, int(self.min_cols_frac * max(1, w)))
        if cols_full < min_cols:
            self.blank += 1
            if self.blank <= self.blank_grace:
                return self.last_valid
            self.last_valid = max(0.0, self.last_valid - 5.0)
            return self.last_valid
        self.blank = 0
        self.hist.append(float(value))
        sm = float(np.median(self.hist))
        if sm > 96.0 and self.last_valid > 90.0:
            sm = 100.0
        if sm < 2.0 and self.last_valid < 4.0:
            sm = 0.0
        self.last_valid = sm
        return sm
