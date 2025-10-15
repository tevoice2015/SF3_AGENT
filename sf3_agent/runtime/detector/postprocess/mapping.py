# sf3_agent/runtime/detector/postprocess/mapping.py
from __future__ import annotations
import numpy as np
from typing import Dict


def model_to_frame_xyxy(xyxy_model: np.ndarray, meta: Dict) -> np.ndarray:
    """
    Convierte cajas en coords del modelo (imgsz x imgsz, tras letterbox) a coords del frame original.
    Inverso de letterbox: quita pad y divide por scale. Luego recorta al tamaño original
    usando el último índice válido (w0-1, h0-1) para evitar problemas al dibujar/redondear.

    Args:
        xyxy_model: np.ndarray de forma (N,4) en coords del canvas letterbox (imgsz x imgsz).
        meta: dict con al menos:
            - "pad": (left, top)
            - "scale": float
            - "orig_wh": (W, H) del frame original

    Returns:
        np.ndarray (N,4) en float32 con (x1, y1, x2, y2) en coords del frame original.
    """
    xyxy_model = np.asarray(xyxy_model, dtype=np.float32)
    left, top = meta["pad"]
    scale = float(meta["scale"])
    w0, h0 = meta["orig_wh"]
    w0 = int(w0)
    h0 = int(h0)

    # Deshacer padding y escala del letterbox
    x1 = (xyxy_model[:, 0] - float(left)) / scale
    y1 = (xyxy_model[:, 1] - float(top)) / scale
    x2 = (xyxy_model[:, 2] - float(left)) / scale
    y2 = (xyxy_model[:, 3] - float(top)) / scale

    # Clip al tamaño original (último índice válido)
    # Evita que x2==W o y2==H provoquen errores en cv2.rectangle / casteos a int
    x1 = np.clip(x1, 0, w0 - 1)
    y1 = np.clip(y1, 0, h0 - 1)
    x2 = np.clip(x2, 0, w0 - 1)
    y2 = np.clip(y2, 0, h0 - 1)

    # Empaquetar y asegurar dtype consistente
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
