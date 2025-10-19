"""Runtime state containers for identity tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

BBox = Tuple[float, float, float, float]


@dataclass(slots=True)
class IdentityRuntimeState:
    """Frame-to-frame tracking state produced by the identity resolver."""

    p1_bbox: Optional[BBox] = None
    p2_bbox: Optional[BBox] = None
    locked: bool = False
    strict_mode: bool = False
    last_flip_ts: Optional[float] = None
    cooldown_left: int = 0
    last_trace: Dict[str, object] = field(default_factory=dict)
