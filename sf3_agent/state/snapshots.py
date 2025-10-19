from __future__ import annotations

from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Dict, Optional, Tuple

from sf3_agent.telemetry.builder import build_telemetry

BBox = Optional[Tuple[int, int, int, int]]
CxCyWh = Optional[Tuple[float, float, float, float]]


def _freeze_any(obj: Any) -> Any:
    """Return an immutable representation of nested lists/dicts."""
    if isinstance(obj, dict):
        frozen = {k: _freeze_any(v) for k, v in obj.items()}
        return MappingProxyType(frozen)
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze_any(v) for v in obj)
    return obj


@dataclass(frozen=True, slots=True)
class Det:
    id: Optional[int]
    cls: str
    xyxy: Tuple[int, int, int, int]
    conf: float


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    cls: str
    xyxy: Tuple[int, int, int, int]
    age: int
    last_seen: int


@dataclass(frozen=True)
class HUDSnapshot:
    hp_p1: float
    hp_p2: float
    meter_p1: float
    meter_p2: float
    meter_raw_p1: float
    meter_raw_p2: float
    meter_presence_p1: Tuple[int, int, int]
    meter_presence_p2: Tuple[int, int, int]
    stock_ge1_p1: bool
    stock_ge1_p2: bool
    hp_drop_p1: float
    hp_drop_p2: float
    meter_gain_p1: float
    meter_gain_p2: float
    recent_hit_on_p1: bool
    recent_hit_on_p2: bool

    # --- Legacy accessors for domain code ---
    @property
    def p1_life(self) -> int:
        return int(round(self.hp_p1))

    @property
    def p2_life(self) -> int:
        return int(round(self.hp_p2))

    @property
    def p1_meter(self) -> float:
        return float(self.meter_p1)

    @property
    def p2_meter(self) -> float:
        return float(self.meter_p2)

    @property
    def p1_stocks(self) -> int:
        return int(bool(self.stock_ge1_p1))

    @property
    def p2_stocks(self) -> int:
        return int(bool(self.stock_ge1_p2))

    @property
    def timer(self) -> int:
        # Timer is not parsed yet; kept for compatibility.
        return 0


@dataclass(frozen=True)
class IdentityRuntimeState:
    bbox_p1: BBox
    bbox_p2: BBox
    cxcywh_p1: CxCyWh
    cxcywh_p2: CxCyWh
    inited: bool
    ready: bool
    palette_locked: bool
    facing_right: Optional[bool] = None
    identity_decision: Optional[str] = None
    identity_confidence: Optional[float] = None
    identity_gap: Optional[float] = None
    identity_uncertain_streak: Optional[int] = None
    identity_freeze: Optional[bool] = None
    identity_switch_count: Optional[int] = None
    identity_cooldown_remaining: Optional[float] = None
    identity_time_since_switch: Optional[float] = None


@dataclass(frozen=True)
class ProjectileTrackSnapshot:
    id: int
    cx: float
    cy: float
    vx: float
    vy: float
    bb: BBox = None
    age: Optional[int] = None
    miss: Optional[int] = None
    extra: MappingProxyType | None = None

    @classmethod
    def from_runtime(cls, data: Dict[str, Any]) -> "ProjectileTrackSnapshot":
        if data is None:
            raise ValueError("projectile track data is None")
        bb = data.get("bb")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            bb_tuple: BBox = (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
        else:
            bb_tuple = None
        extra_keys = {
            k: v
            for k, v in data.items()
            if k not in {"id", "bb", "cx", "cy", "vx", "vy", "age", "miss"}
        }
        extra_proxy = (
            MappingProxyType({k: _freeze_any(v) for k, v in extra_keys.items()})
            if extra_keys
            else None
        )
        return cls(
            id=int(data.get("id", -1)),
            cx=float(data.get("cx", 0.0)),
            cy=float(data.get("cy", 0.0)),
            vx=float(data.get("vx", 0.0)),
            vy=float(data.get("vy", 0.0)),
            bb=bb_tuple,
            age=int(data["age"]) if data.get("age") is not None else None,
            miss=int(data["miss"]) if data.get("miss") is not None else None,
            extra=extra_proxy,
        )

    def summary(self) -> Dict[str, float]:
        return {
            "id": self.id,
            "cx": self.cx,
            "cy": self.cy,
            "vx": self.vx,
            "vy": self.vy,
        }


@dataclass(frozen=True)
class DetectionSnapshot:
    fighters: Tuple[Any, ...] = field(default_factory=tuple)
    all_objects: Tuple[Any, ...] = field(default_factory=tuple)
    projectile_candidates: Tuple[Any, ...] = field(default_factory=tuple)
    projectile_tracks: Tuple[ProjectileTrackSnapshot, ...] = field(
        default_factory=tuple
    )
    projectile_classes: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "fighters", tuple(_freeze_any(v) for v in self.fighters)
        )
        object.__setattr__(
            self, "all_objects", tuple(_freeze_any(v) for v in self.all_objects)
        )
        object.__setattr__(
            self,
            "projectile_candidates",
            tuple(_freeze_any(v) for v in self.projectile_candidates),
        )
        object.__setattr__(self, "projectile_tracks", tuple(self.projectile_tracks))
        object.__setattr__(
            self, "projectile_classes", frozenset(self.projectile_classes)
        )


@dataclass(frozen=True)
class TrackingSnapshot:
    frame_idx: int
    tracks: Tuple[Track, ...]
    lost_ids: Tuple[int, ...] | None = None
    new_ids: Tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tracks", tuple(self.tracks))
        if self.lost_ids is not None:
            object.__setattr__(self, "lost_ids", tuple(self.lost_ids))
        if self.new_ids is not None:
            object.__setattr__(self, "new_ids", tuple(self.new_ids))


@dataclass(frozen=True)
class GameState(MappingABC):
    frame_index: int
    timestamp: float
    base_size: Tuple[int, int]
    hud: HUDSnapshot
    tracking: IdentityRuntimeState
    detections: DetectionSnapshot
    config: Any | None = None
    extras: MappingProxyType | None = None
    _telemetry_cache: MappingProxyType | None = field(
        init=False, default=None, repr=False
    )

    def __post_init__(self) -> None:
        extras = self.extras
        if extras is not None and not isinstance(extras, MappingProxyType):
            object.__setattr__(self, "extras", MappingProxyType(dict(extras)))
        object.__setattr__(self, "_telemetry_cache", None)

    def __getitem__(self, key: str) -> Any:
        return self._telemetry_map()[key]

    def __iter__(self):
        return iter(self._telemetry_map())

    def __len__(self) -> int:
        return len(self._telemetry_map())

    def get(self, key: str, default: Any = None) -> Any:
        return self._telemetry_map().get(key, default)

    @property
    def telemetry(self) -> Dict[str, Any]:
        return dict(self._telemetry_map())

    def as_dict(self) -> Dict[str, Any]:  # alias for callers expecting dict
        return self.telemetry

    @property
    def projectiles_summary(self) -> Tuple[Dict[str, float], ...]:
        return tuple(p.summary() for p in self.detections.projectile_tracks)

    def _telemetry_map(self) -> MappingProxyType:
        cache = object.__getattribute__(self, "_telemetry_cache")
        if cache is None:
            cache = build_telemetry(self)
            object.__setattr__(self, "_telemetry_cache", cache)
        return cache


@dataclass(frozen=True, slots=True)
class Observation:
    """Unified perception bundle for a frame."""

    frame_idx: int
    dets: Tuple["Det", ...]
    tracking: TrackingSnapshot
    hud: HUDSnapshot

    def __post_init__(self) -> None:
        object.__setattr__(self, "dets", tuple(self.dets))


@dataclass(frozen=True, slots=True)
class GameStateSnapshot:
    """Lightweight snapshot used by domain consumers."""

    frame_idx: int
    hud: HUDSnapshot
    momentum: float | None = None


__all__ = [
    "GameState",
    "GameStateSnapshot",
    "HUDSnapshot",
    "Det",
    "Track",
    "IdentityRuntimeState",
    "DetectionSnapshot",
    "TrackingSnapshot",
    "ProjectileTrackSnapshot",
    "Observation",
]
