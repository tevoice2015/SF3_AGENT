# runtime/window_target.py
from __future__ import annotations

from typing import Iterable, Optional

try:
    import win32gui  # type: ignore
    import win32con  # type: ignore
except Exception:  # pragma: no cover
    win32gui = win32con = None  # type: ignore


class WindowTarget:
    """Encapsula la deteccion y validacion de la ventana destino."""

    def __init__(self, allowed_keywords: Iterable[str]):
        self.allowed = [k.lower() for k in allowed_keywords if k]
        self._hwnd: Optional[int] = None

    def refresh(self) -> Optional[int]:
        """Busca una ventana que coincida con los keywords configurados."""
        if win32gui is None:
            return None
        handles: list[int] = []

        def _enum(hwnd, _):  # type: ignore[misc]
            try:
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd).lower()
                    if any(k in title for k in self.allowed):
                        handles.append(hwnd)
            except Exception:
                pass
            return True

        try:
            win32gui.EnumWindows(_enum, None)
        except Exception:
            return None
        self._hwnd = handles[0] if handles else None
        return self._hwnd

    def ensure(self) -> Optional[int]:
        if win32gui is None:
            return None
        if self._hwnd is None:
            return self.refresh()
        try:
            if not win32gui.IsWindow(self._hwnd):
                return self.refresh()
        except Exception:
            return self.refresh()
        return self._hwnd

    def is_active(self) -> bool:
        if win32gui is None:
            return True  # assume focus en ausencia de Win32
        try:
            fg = win32gui.GetForegroundWindow()
            if not fg:
                return False
            title = win32gui.GetWindowText(fg).lower()
            if any(k in title for k in self.allowed):
                self._hwnd = fg
                return True
            handle = self.ensure()
            return bool(handle and fg == handle)
        except Exception:
            return False

    def focus(self) -> bool:
        """Intenta traer la ventana objetivo al frente."""
        if win32gui is None:
            return True
        hwnd = self.ensure()
        if not hwnd:
            return False
        try:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        except Exception:
            pass
        try:
            win32gui.SetForegroundWindow(hwnd)
            return True
        except Exception:
            pass
        try:
            win32gui.BringWindowToTop(hwnd)
            win32gui.SetActiveWindow(hwnd)
        except Exception:
            return False
        try:
            cur = win32gui.GetForegroundWindow()
            return bool(cur and cur == hwnd)
        except Exception:
            return False

    @property
    def hwnd(self) -> Optional[int]:
        return self._hwnd
