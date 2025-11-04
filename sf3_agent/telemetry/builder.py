from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from sf3_agent.state import GameState


JsonLike = Any


def _sanitize(value: Any) -> JsonLike:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {k: _sanitize(v) for k, v in value.items()}
    if isinstance(value, set):
        return [_sanitize(v) for v in value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_sanitize(v) for v in value]
    return repr(value)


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

    extras_mapping = dict(state.extras) if state.extras is not None else {}
    reserved_keys = {
        "feature_set",
        "valid_for_ml",
        "actions_gate_mode",
        "actions_gate_allowed",
        "actions_gate_reasons",
        "actions_gate_action",
    }
    reserved_values: Dict[str, Any] = {
        key: _sanitize(extras_mapping[key])
        for key in reserved_keys
        if key in extras_mapping
    }

    if include_extras and extras_mapping:
        for key, value in extras_mapping.items():
            if key in reserved_keys:
                continue
            telemetry[key] = _sanitize(value)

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

    if telemetry.get("feature_set") is None:
        feature_set_value = reserved_values.get("feature_set")
        if feature_set_value is not None:
            telemetry["feature_set"] = feature_set_value

    for key in reserved_keys - {"feature_set"}:
        if key not in telemetry:
            value = reserved_values.get(key)
            if value is not None:
                telemetry[key] = value

    defense_block = extras_mapping.get("defense")
    if isinstance(defense_block, Mapping):
        projectile_info = defense_block.get("projectile")
        if isinstance(projectile_info, Mapping):
            triggered = projectile_info.get("triggered")
            telemetry["proj_defense_triggered"] = bool(
                triggered if triggered is not None else projectile_info.get("action")
            )
            key_map = {
                "action": "proj_defense_action",
                "chosen": "proj_defense_chosen",
                "lane": "proj_defense_lane",
                "mode": "proj_defense_mode",
                "dx_px": "proj_defense_dx_px",
                "use_velocity": "proj_defense_use_velocity",
                "tti_frames": "proj_defense_tti_frames",
                "taps_used": "proj_defense_taps_used",
                "corner": "proj_defense_corner",
                "reason": "proj_defense_reason",
                "confidence": "proj_defense_confidence",
                "frame": "proj_defense_frame",
                "block_hold_ms": "proj_defense_block_hold_ms",
                "parry_tap_ms": "proj_defense_parry_tap_ms",
            }
            for src, dst in key_map.items():
                if src in projectile_info and projectile_info[src] is not None:
                    telemetry[dst] = _sanitize(projectile_info[src])

    return MappingProxyType(telemetry)


__all__ = ["build_telemetry"]
