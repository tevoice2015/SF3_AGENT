# runtime/hud_parser.py
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
from typing import Tuple
import numpy as np
import cv2

# Base de referencia para coordenadas de HUD
BASE_W, BASE_H = 384, 224

# --------- BARRAS DE VIDA (HUD a 384x224) ----------
# (movido desde el main)  :contentReference[oaicite:1]{index=1}
ROI_HP_P1: Tuple[int, int, int, int] = (8, 17, 168, 22)
ROI_HP_P2: Tuple[int, int, int, int] = (216, 17, 376, 22)

# HSV del â€œfillâ€ de vida (verdeâ†’amarilloâ†’naranja)  :contentReference[oaicite:2]{index=2}
HSV_HEALTH_RANGES = (
    (np.array((50, 110, 120), np.uint8), np.array((85, 255, 255), np.uint8)),  # verde
    (
        np.array((20, 120, 140), np.uint8),
        np.array((35, 255, 255), np.uint8),
    ),  # amarillo
    (
        np.array((8, 120, 120), np.uint8),
        np.array((20, 255, 255), np.uint8),
    ),  # naranja/rojo
)
THRESH_FRACTION = 0.28
MIN_COLS = 4

# --------- BARRAS DE METER (HUD a 384x224) ----------
# (movido desde el main)  :contentReference[oaicite:3]{index=3}
ROI_METER_P1: Tuple[int, int, int, int] = (47, 212, 160, 215)  # IZQâ†’DER
ROI_METER_P2: Tuple[int, int, int, int] = (223, 212, 335, 215)  # DERâ†’IZQ

# ROIs del dÃ­gito (stocks SA)  :contentReference[oaicite:4]{index=4}
ROI_METER_DIGIT_P1: Tuple[int, int, int, int] = (22, 202, 32, 215)
ROI_METER_DIGIT_P2: Tuple[int, int, int, int] = (350, 202, 361, 215)

# HSV del azul/cian del meter  :contentReference[oaicite:5]{index=5}
HSV_METER_RANGES = (
    (np.array((82, 70, 100), np.uint8), np.array((110, 255, 255), np.uint8)),
)
THRESH_METER_FRACTION = 0.15
METER_GAP_TOL = 4


# ---------- Helpers ----------
def _roi(img: np.ndarray, xyxy: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = xyxy
    return img[y1:y2, x1:x2]


def _mask_hsv_any(hsv: np.ndarray, ranges) -> np.ndarray:
    m = None
    for lo, hi in ranges:
        mi = cv2.inRange(hsv, lo, hi)
        m = mi if m is None else cv2.bitwise_or(m, mi)
    return m if m is not None else np.zeros(hsv.shape[:2], np.uint8)


def _column_fill_fraction(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    col_hits = (mask > 0).sum(axis=0)
    h = mask.shape[0]
    cols_full = (col_hits >= int(THRESH_FRACTION * max(1, h))).sum()
    return 100.0 * cols_full / max(1, mask.shape[1])


# ---------- Vida ----------
def compute_health_from_roi(roi_bgr: np.ndarray) -> float:
    """
    Retorna % de vida (0â€“100) contando columnas â€œllenasâ€ dentro de los rangos HSV.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = _mask_hsv_any(hsv, HSV_HEALTH_RANGES)
    pct = _column_fill_fraction(mask)
    # PequeÃ±a limpieza: si queda ruido, recorta negativos y >100
    return max(0.0, min(100.0, float(pct)))


# ---------- Meter ----------
def _meter_lr_percent(roi_bgr: np.ndarray, left_to_right: bool) -> float:
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = _mask_hsv_any(hsv, HSV_METER_RANGES)
    # si la barra es DERâ†’IZQ, espeja para contar de IZQâ†’DER
    if not left_to_right:
        mask = np.fliplr(mask)
    # tolera pequeÃ±os huecos
    if METER_GAP_TOL > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (METER_GAP_TOL, 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    return _column_fill_fraction(mask)


# Rango de amarillos del trazo (HSV). Laxo para distintos stages.
HSV_YELLOW_DIGIT = (
    np.array((15, 120, 120), np.uint8),
    np.array((45, 255, 255), np.uint8),
)


def compute_meter_from_roi(
    roi_bgr: np.ndarray,
    side: str = "left",
    return_presence: bool = False,
):
    """
    Retorna % del METER (0â€“100). side='left' â†’ IZQâ†’DER, 'right' â†’ DERâ†’IZQ.
    Si return_presence=True, retorna (pct, (onpx, cols_full, w)).
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return (0.0, (0, 0, 0)) if return_presence else 0.0

    lr = True if side.lower().startswith("l") else False

    # mÃ¡scara HSV del color del meter
    hsv = cv2.cvtColor(np.ascontiguousarray(roi_bgr), cv2.COLOR_BGR2HSV)
    mask = _mask_hsv_any(hsv, HSV_METER_RANGES)
    if not lr:
        mask = np.fliplr(mask)
    # tolera huecos pequeÃ±os
    if METER_GAP_TOL > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (METER_GAP_TOL, 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    # % por columnas â€œllenasâ€
    h, w = mask.shape[:2]
    cols = (mask > 0).mean(axis=0) if w > 0 else np.zeros((1,), np.float32)
    cols_full = int((cols >= THRESH_METER_FRACTION).sum())
    pct = 100.0 * cols_full / float(max(1, w))
    pct = max(0.0, min(100.0, float(pct)))

    if return_presence:
        onpx = int((mask > 0).sum())
        return pct, (onpx, cols_full, w)
    return pct


# ---------- Estabilizador de METER ----------
@dataclass
class MeterStabilizerMTR:
    """
    Suaviza el % de meter y expone delta reciente (para hit-confirm/ametrallar ML).
    """

    win: int = 12
    ema: float = 0.6

    def __post_init__(self):
        self.buf = deque(maxlen=int(self.win))
        self.smoothed = 0.0

    def update(self, raw_pct: float) -> Tuple[float, float]:
        self.buf.append(float(raw_pct))
        if not self.buf:
            return 0.0, 0.0
        # EMA simple
        self.smoothed = (
            self.ema * float(self.buf[-1]) + (1.0 - self.ema) * self.smoothed
        )
        # delta reciente (Ãºltimos 4 frames aprox.)
        recent = list(self.buf)[-4:]
        delta = (recent[-1] - recent[0]) if len(recent) >= 2 else 0.0
        return self.smoothed, delta


# ---------- Dígito de stocks (heurística >=1) ----------
def _bin_white_fore(roi_bgr: np.ndarray) -> np.ndarray:
    """Blanco=255, negro=0 (sin 'close' para no tapar el agujero del 0)."""
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros((1, 1), np.uint8)
    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def _has_enclosed_white_hole(
    bw_white_fore: np.ndarray,
    min_frac=0.06,
    max_frac=0.45,
    cx_lo=0.28,
    cx_hi=0.72,
    cy_lo=0.28,
    cy_hi=0.72,
) -> bool:
    """True si hay una isla BLANCA cerrada (agujero del 0) con centro ~central."""
    if bw_white_fore is None or bw_white_fore.size == 0:
        return False
    h, w = bw_white_fore.shape[:2]
    area = float(h * w)
    ff = bw_white_fore.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 128)  # pinta el fondo conectado al borde
    holes = (ff == 255).astype(np.uint8) * 255
    if holes.sum() == 0:
        return False
    cnts, _ = cv2.findContours(holes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        a = cv2.contourArea(c)
        if not (min_frac * area <= a <= max_frac * area):
            continue
        M = cv2.moments(c)
        if M["m00"] <= 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        if (cx_lo * w) <= cx <= (cx_hi * w) and (cy_lo * h) <= cy <= (cy_hi * h):
            return True
    return False


def meter_digit_is_zero(roi_digit_bgr: np.ndarray) -> bool:
    """True si el dÃ­gito es '0' (agujero blanco central cerrado por el trazo)."""
    if roi_digit_bgr is None or roi_digit_bgr.size == 0:
        return False
    H, W = roi_digit_bgr.shape[:2]
    inner = roi_digit_bgr[1 : max(1, H - 1), 1 : max(1, W - 1)]  # evita borde del marco
    bw = _bin_white_fore(inner)
    return _has_enclosed_white_hole(bw)


def _yellow_center_fraction(roi_bgr: np.ndarray, center_frac=0.5) -> float:
    """FracciÃ³n de pÃ­xeles amarillos dentro de una ventana central (para 1/2/3)."""
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    H, W = roi_bgr.shape[:2]
    pad_x = int((1.0 - center_frac) * W / 2.0)
    pad_y = int((1.0 - center_frac) * H / 2.0)
    cx0, cx1 = max(0, pad_x), min(W, W - pad_x)
    cy0, cy1 = max(0, pad_y), min(H, H - pad_y)
    center = roi_bgr[cy0:cy1, cx0:cx1]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    lo, hi = HSV_YELLOW_DIGIT
    mask = cv2.inRange(hsv, lo, hi)
    frac = float((mask > 0).sum()) / float(mask.size + 1e-6)
    return frac


def meter_stock_ge1_from_digit_hybrid(roi_digit_bgr: np.ndarray) -> bool:
    """
    v6-like:
      1) Si la ventana central tiene suficiente amarillo -> stock â‰¥1 (no-0).
      2) Si no, chequea el 'agujero' del 0 -> si hay, es 0 (sin stock).
      3) En caso dudoso, inclina a no-0 si algo de amarillo hay.
    """
    if roi_digit_bgr is None or roi_digit_bgr.size == 0:
        return False
    frac_y = _yellow_center_fraction(
        roi_digit_bgr, center_frac=0.5
    )  # ventana 50% central
    if frac_y >= 0.12:  # umbral tÃ­pico con ROIs estrechos
        return True  # 1/2/3
    # No hay amarillo suficiente en el centro; Â¿es un 0?
    if meter_digit_is_zero(roi_digit_bgr):
        return False  # 0
    # Fallback suave: si hay algo de amarillo (â‰¥ 5%), asumimos no-0
    return frac_y >= 0.05
