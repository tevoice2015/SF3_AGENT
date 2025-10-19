from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from sf3_agent.state import GameState


def build_telemetry(
    state: "GameState", *, include_extras: bool = True
) -> MappingProxyType:
    hud = state.hud
    tracking = state.tracking
    detections = state.detections

    telemetry: Dict[str, Any] = {
        "frame_index": state.frame_index,
        "timestamp": float(state.timestamp),
        "hp_p1": hud.hp_p1,
        "hp_p2": hud.hp_p2,
        "hp_drop_p1": hud.hp_drop_p1,
        "hp_drop_p2": hud.hp_drop_p2,
        "recent_hit_on_p1": hud.recent_hit_on_p1,
        "recent_hit_on_p2": hud.recent_hit_on_p2,
        "io_meter_p1": hud.meter_p1,
        "io_meter_p2": hud.meter_p2,
        "io_meter_raw_p1": hud.meter_raw_p1,
        "io_meter_raw_p2": hud.meter_raw_p2,
        "io_meter_gain_recent_p1": hud.meter_gain_p1,
        "io_meter_gain_recent_p2": hud.meter_gain_p2,
        "sa_stock_ge1_p1": hud.stock_ge1_p1,
        "sa_stock_ge1_p2": hud.stock_ge1_p2,
        "meter_presence_p1": hud.meter_presence_p1,
        "meter_presence_p2": hud.meter_presence_p2,
        "bbox_p1": tracking.cxcywh_p1,
        "bbox_p2": tracking.cxcywh_p2,
        "bbox_raw_p1": tracking.bbox_p1,
        "bbox_raw_p2": tracking.bbox_p2,
        "projectiles": [p.summary() for p in detections.projectile_tracks],
    }

    if tracking.identity_decision is not None:
        telemetry["id_decision"] = tracking.identity_decision
    if tracking.identity_confidence is not None:
        telemetry["id_confidence"] = tracking.identity_confidence
    if tracking.identity_gap is not None:
        telemetry["id_gap_h0"] = tracking.identity_gap
    if tracking.identity_uncertain_streak is not None:
        telemetry["id_uncertain_streak"] = tracking.identity_uncertain_streak
    if tracking.identity_freeze is not None:
        telemetry["id_freeze"] = tracking.identity_freeze
    if tracking.identity_switch_count is not None:
        telemetry["id_switch_count"] = tracking.identity_switch_count
    if tracking.identity_cooldown_remaining is not None:
        telemetry["id_cooldown_remaining"] = tracking.identity_cooldown_remaining
    if tracking.identity_time_since_switch is not None:
        telemetry["id_time_since_switch"] = tracking.identity_time_since_switch

    if include_extras and state.extras is not None:
        telemetry.update(dict(state.extras))

    return MappingProxyType(telemetry)


__all__ = ["build_telemetry"]
