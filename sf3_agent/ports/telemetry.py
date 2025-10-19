from __future__ import annotations

from typing import Mapping, Any, Protocol, runtime_checkable


@runtime_checkable
class TelemetryLogger(Protocol):
    """Interface consumed by the runtime loop to emit telemetry frames."""

    def log_frame(self, telemetry: Mapping[str, Any]) -> None: ...

    def maybe_flush(self) -> None: ...

    def dump(self) -> None: ...
