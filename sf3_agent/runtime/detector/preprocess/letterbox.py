from __future__ import annotations
import numpy as np
from typing import Dict, Tuple
import cv2  # al final para satisfacer linters si cv2 no está en todos los entornos


def letterbox(frame_bgr: np.ndarray, imgsz: int) -> Tuple[np.ndarray, Dict]:
    """Redimensiona manteniendo aspecto a imgsz (cuadrado) con padding.
    Devuelve (img_bgr_resized, meta) donde meta tiene:
      - orig_wh: (W,H) originales
      - new_wh:  (Wn,Hn) tras escalar
      - scale:   factor de escala aplicado
      - pad:     (pad_w, pad_h) aplicado (mitad a cada lado)
    """
    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty frame for letterbox")
    scale = min(imgsz / w, imgsz / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)

    # Pad to square imgsz x imgsz
    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    meta = {
        "orig_wh": (w, h),
        "new_wh": (new_w, new_h),
        "scale": scale,
        "pad": (left, top),  # offset superior-izquierdo
        "imgsz": imgsz,
    }
    return out, meta


# dependencia local para evitar imports globales en módulos
