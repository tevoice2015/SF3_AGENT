from __future__ import annotations

from typing import Protocol


class InputBackend(Protocol):
    """Puerto mínimo que abstrae el backend físico de entradas."""

    def ensure_ready(self) -> bool:
        """Garantiza que el backend esté listo para enviar eventos."""
        ...

    def focus(self) -> bool:
        """Intenta forzar el foco en el destino de entrada."""
        ...

    def press(self, key: str) -> None:
        """Genera un evento de tecla presionada."""
        ...

    def release(self, key: str) -> None:
        """Genera un evento de tecla liberada."""
        ...
