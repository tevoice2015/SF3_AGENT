from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Protocol

from sf3_agent.ports.input_backend import InputBackend
from sf3_agent.runtime.window_target import WindowTarget

DEFAULT_WINDOW_KEYWORDS = [
    "fightcade",
    "sf3_debug",
    "sf3-agent debug",
]


class KeyDriver(Protocol):
    """Protocolo para drivers que generan eventos de teclado."""

    def press(self, key: str) -> None: ...

    def release(self, key: str) -> None: ...


class PyDirectInputDriver:
    """Driver basado en pydirectinput."""

    def __init__(self) -> None:
        try:
            import pydirectinput as _pdi  # type: ignore[import]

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


@dataclass
class WindowedInputBackend(InputBackend):
    """Backend que combina un driver con un objetivo de ventana."""

    window: WindowTarget
    driver: KeyDriver
    refresh_on_check: bool = True

    def ensure_ready(self) -> bool:
        if self.window.is_active():
            return True
        if not self.refresh_on_check:
            return False
        self.window.refresh()
        return self.window.is_active()

    def focus(self) -> bool:
        try:
            return bool(self.window.focus())
        except Exception:
            return False

    def press(self, key: str) -> None:
        if self.ensure_ready():
            self.driver.press(key)

    def release(self, key: str) -> None:
        if self.ensure_ready():
            self.driver.release(key)


@dataclass
class MockInputBackend(InputBackend):
    """Backend de prueba que captura eventos pero no interactúa con el SO."""

    active: bool = True
    events: List[tuple[str, str]] = field(default_factory=list)

    def ensure_ready(self) -> bool:
        return self.active

    def focus(self) -> bool:
        return True

    def press(self, key: str) -> None:
        if self.ensure_ready():
            self.events.append(("press", key))

    def release(self, key: str) -> None:
        if self.ensure_ready():
            self.events.append(("release", key))


def _merge_keywords(window_keywords: Optional[Iterable[str]]) -> List[str]:
    merged: List[str] = []
    seen = set()
    for kw in list(DEFAULT_WINDOW_KEYWORDS) + list(window_keywords or []):
        if not isinstance(kw, str):
            continue
        norm = kw.strip().lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        merged.append(kw)
    return merged


def build_input_backend(
    kind: str = "win32", window_keywords: Optional[Iterable[str]] = None
) -> InputBackend:
    """Factory principal para backends de entrada."""

    kind_norm = (kind or "win32").lower()

    if kind_norm == "mock":
        return MockInputBackend()

    keywords = _merge_keywords(window_keywords)
    driver: KeyDriver = PyDirectInputDriver()
    window = WindowTarget(keywords)

    if kind_norm in {"win32", "dxvk"}:
        return WindowedInputBackend(window=window, driver=driver)

    raise ValueError(f"Backend de input no soportado: {kind}")


# Aka legacy name for backwards compatibility
KeyBackend = PyDirectInputDriver
