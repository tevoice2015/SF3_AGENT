from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

from sf3_agent.state import Det, TrackingSnapshot

BBox = tuple[int, int, int, int]


@runtime_checkable
class IdentityTrackerPort(Protocol):
    """Minimal behaviour expected from identity trackers in the runtime loop."""

    def set_frame(self, frame_bgr: np.ndarray) -> None: ...

    def set_face_histograms(self, face_p1: Any, face_p2: Any) -> None: ...

    def step(self, frame_idx: int, dets: Sequence[Det]) -> TrackingSnapshot: ...

    def ready_for_policy(self) -> bool: ...

    @property
    def last_trace(self) -> Mapping[str, Any]: ...

    @property
    def bb_p1(self) -> Optional[BBox]: ...

    @property
    def bb_p2(self) -> Optional[BBox]: ...

    @property
    def inited(self) -> bool: ...

    @property
    def palette_locked(self) -> bool: ...
