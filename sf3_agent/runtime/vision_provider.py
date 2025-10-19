# runtime/vision_provider.py
"""
Proveedor de visión para SF3 (Windows):
- WindowCapture: captura el *área cliente* de una ventana por substring del título.
- YOLODetector: wrapper para Ultralytics YOLO con:
    * detect_all(frame_bgr) -> [{bb:(x,y,w,h), conf:float, cls:str, cls_id:int}, ...]
    * detect(frame_bgr) -> [(bb, conf), ...]  # compat: solo fighters (no proyectiles), top-2
"""

from __future__ import annotations
from typing import List, Tuple, Optional, Dict, Any
import ctypes
import ctypes.wintypes as W
import mss
import numpy as np
import cv2

from sf3_agent.ports.vision import FrameCapture, Detector

# -------------------------------------------------------------
# Utilidades Win32
# -------------------------------------------------------------
user32 = ctypes.WinDLL("user32", use_last_error=True)

EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, W.HWND, ctypes.c_void_p)


def _is_window_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def _get_class_name(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value or ""


def _get_window_rect(hwnd: int) -> Tuple[int, int, int, int]:
    rect = W.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)


def _window_area(hwnd: int) -> int:
    try:
        left, top, right, bottom = _get_window_rect(hwnd)
        return max(0, right - left) * max(0, bottom - top)
    except Exception:
        return 0


def _get_window_text(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value or ""


def _is_window_visible(hwnd: int) -> bool:
    return bool(user32.IsWindowVisible(hwnd))


def find_window_by_substr(substr: str) -> Optional[int]:
    """
    Encuentra el mejor HWND cuyo título contiene 'substr' (case-insensitive),
    ignorando consolas y ventanas invisibles/minimizadas. Devuelve la de mayor área.
    """
    substr = (substr or "").strip()
    if not substr:
        return None

    matches: List[int] = []

    @EnumWindowsProc
    def enum_proc(hwnd, lparam):
        if not _is_window_visible(hwnd):
            return True
        if _is_window_minimized(hwnd):
            return True

        title = _get_window_text(hwnd)
        if not title.strip():
            return True

        # Ignorar consolas
        cls = _get_class_name(hwnd)
        if cls == "ConsoleWindowClass":
            return True

        if substr.lower() in title.lower():
            matches.append(hwnd)
        return True

    user32.EnumWindows(enum_proc, 0)
    if not matches:
        return None

    # Elegir la de mayor área
    matches.sort(key=_window_area, reverse=True)
    return matches[0]


def get_client_rect_screen(hwnd: int) -> Tuple[int, int, int, int]:
    """(L,T,R,B) del rectángulo *cliente* en coords de pantalla (sin bordes)."""
    rect = W.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise ctypes.WinError(ctypes.get_last_error())
    pt = W.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        raise ctypes.WinError(ctypes.get_last_error())
    L, T = int(pt.x), int(pt.y)
    R, B = L + int(rect.right - rect.left), T + int(rect.bottom - rect.top)
    return L, T, R, B


def rect_to_bb(x1, y1, x2, y2) -> Tuple[int, int, int, int]:
    x = int(round(x1))
    y = int(round(y1))
    w = int(round(x2 - x1))
    h = int(round(y2 - y1))
    return x, y, max(1, w), max(1, h)


# -------------------------------------------------------------
# Captura de ventana
# -------------------------------------------------------------
class WindowCapture(FrameCapture):
    """
    Captura el *cliente* de la ventana (sin marcos). Devuelve BGR np.ndarray y tamaño nativo.
    """

    def __init__(self, window_title_substr: str):
        self.window_substr = (window_title_substr or "").strip()
        self.hwnd: Optional[int] = find_window_by_substr(self.window_substr)
        self._sct = mss.mss()

    def _refresh_hwnd(self):
        # Sólo reintenta si no tenemos HWND válido/visible
        if (
            self.hwnd is None
            or not _is_window_visible(self.hwnd)
            or _is_window_minimized(self.hwnd)
        ):
            self.hwnd = find_window_by_substr(self.window_substr)

    def grab_client(self) -> Tuple[np.ndarray, int, int]:
        """
        Returns: (frame_bgr, w, h)
        """
        self._refresh_hwnd()
        if not self.hwnd:
            # <-- bug fix: usar self.window_substr (antes decía self.substr)
            raise RuntimeError(
                f"No se encontró ventana con substring={self.window_substr!r}. "
                "Prueba con un substring más específico (p. ej. nombre del emulador + juego)."
            )

        L, T, R, B = get_client_rect_screen(self.hwnd)
        w = max(1, R - L)
        h = max(1, B - T)
        monitor = {"left": int(L), "top": int(T), "width": int(w), "height": int(h)}
        shot = self._sct.grab(monitor)
        frame = np.frombuffer(shot.rgb, dtype=np.uint8).reshape(h, w, 3)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return frame_bgr, int(w), int(h)


# -------------------------------------------------------------
# Detector YOLO (Ultralytics)
# -------------------------------------------------------------
class YOLODetector(Detector):
    """
    Envoltorio de Ultralytics YOLO.
    - model_path: ruta al .pt
    - conf: confianza mínima
    - device: 'cpu' o 'cuda:0', etc.
    """

    def __init__(
        self, model_path: str, conf: float = 0.25, device: Optional[str] = None
    ):
        try:
            from ultralytics import (
                YOLO,
            )  # import local en runtime para evitar dependencia dura al arrancar
        except Exception as e:
            raise RuntimeError(f"Ultralytics YOLO no disponible: {e}")

        self._YOLO = YOLO  # guardamos la clase por si se quiere reinstanciar
        self.model = YOLO(model_path)
        if device:
            try:
                self.model.to(device)
            except Exception:
                # algunos backends no exponen .to(); ignoramos silenciosamente
                pass
        # Mínima confianza
        try:
            self.model.overrides["conf"] = float(conf)
        except Exception:
            self.model.conf = float(conf)  # compat con versiones viejas

        # Nombres de clases
        try:
            names = self.model.model.names  # tipo dict/list
        except Exception:
            names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            self._class_names: Dict[int, str] = {
                int(k): str(v) for k, v in names.items()
            }
        elif isinstance(names, (list, tuple)):
            self._class_names = {i: str(n) for i, n in enumerate(names)}
        else:
            self._class_names = {}

    @property
    def class_names(self) -> Dict[int, str]:
        return dict(self._class_names)

    def _iter_boxes(self, frame_bgr: np.ndarray):
        """
        Itera sobre boxes del primer resultado. Devuelve lista de tuplas:
        (x1, y1, x2, y2, conf, cls_id)
        """
        res = self.model(frame_bgr, verbose=False)[0]
        out: List[Tuple[float, float, float, float, float, int]] = []
        try:
            boxes = res.boxes
            xyxy = boxes.xyxy.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            try:
                cls_ids = boxes.cls.cpu().numpy().astype(int)
            except Exception:
                cls_ids = np.zeros((xyxy.shape[0],), dtype=int)
            for (x1, y1, x2, y2), cf, cid in zip(xyxy, conf, cls_ids):
                out.append(
                    (float(x1), float(y1), float(x2), float(y2), float(cf), int(cid))
                )
        except Exception:
            # Compat con APIs viejas
            try:
                for i in range(len(res)):
                    b = res[i].boxes
                    (x1, y1, x2, y2) = map(float, b.xyxy[0].cpu().numpy())
                    cf = float(getattr(b, "conf", [1.0])[0])
                    cid = int(getattr(b, "cls", [0])[0])
                    out.append((x1, y1, x2, y2, cf, cid))
            except Exception as e:
                raise RuntimeError(f"YOLO: no pude extraer boxes: {e}")
        return out

    def detect_all(self, frame_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Devuelve todas las detecciones como dicts: {'bb':(x,y,w,h),'conf':float,'cls':str,'cls_id':int}
        Ordenado por confianza descendente.
        """
        boxes = self._iter_boxes(frame_bgr)
        out: List[Dict[str, Any]] = []
        for x1, y1, x2, y2, cf, cid in boxes:
            bb = rect_to_bb(x1, y1, x2, y2)
            name = self._class_names.get(int(cid), str(int(cid)))
            out.append({"bb": bb, "conf": float(cf), "cls": name, "cls_id": int(cid)})
        out.sort(key=lambda d: d["conf"], reverse=True)
        return out

    def detect(
        self, frame_bgr: np.ndarray
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """
        Compatibilidad con versiones anteriores del loop:
        - Filtra proyectiles por nombre ('projectile') y devuelve **top-2** solo fighters.
        """
        all_dets = self.detect_all(frame_bgr)
        filtered = [
            d for d in all_dets if str(d.get("cls", "")).lower() != "projectile"
        ]
        return [(d["bb"], d["conf"]) for d in filtered[:2]]
