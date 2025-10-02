# runtime/input_backend.py
from __future__ import annotations


class KeyBackend:
    """Wrapper del backend de entrada físico (pydirectinput)."""

    def __init__(self) -> None:
        try:
            import pydirectinput as _pdi

            _pdi.FAILSAFE = False
            _pdi.PAUSE = 0
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "Instala pydirectinput: pip install pydirectinput"
            ) from exc
        self._pdi = _pdi

    def press(self, key: str) -> None:
        self._pdi.keyDown(key)

    def release(self, key: str) -> None:
        self._pdi.keyUp(key)
