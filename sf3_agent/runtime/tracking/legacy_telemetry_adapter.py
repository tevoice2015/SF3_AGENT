"""Helpers to translate v2 telemetry into legacy-friendly traces."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional


def to_legacy_trace(trace: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Normalize any identity trace to the legacy dashboard schema."""
    trace = trace or {}
    mix_h1 = _to_float(trace.get("mix_h1"))
    mix_h2 = _to_float(trace.get("mix_h2"))
    gap = None
    if mix_h1 is not None and mix_h2 is not None:
        gap = abs(mix_h1 - mix_h2)

    decision = trace.get("decision")
    if decision not in {"h1", "h2", "keep"}:
        decision = trace.get("decision_h1") or trace.get("decision_h2") or None
    if decision is None and gap is not None:
        decision = "keep"

    return {
        "decision": decision,
        "mix_h1": mix_h1,
        "mix_h2": mix_h2,
        "gap": gap,
        "strict_mode": bool(trace.get("strict_mode", False)),
        "cooldown_left": _to_float(trace.get("cooldown_left")),
        "flips_prevented": int(trace.get("flips_prevented", 0) or 0),
        "locked": bool(trace.get("locked", False)),
        "delta_color": _to_float(trace.get("delta_color")),
        "missing_h1": trace.get("missing_h1"),
        "missing_h2": trace.get("missing_h2"),
        "iou_last": _to_float(trace.get("iou_last")),
        "freeze_mode": trace.get("freeze_mode"),
        "flip_guard_reason": trace.get("flip_guard_reason"),
        "samples_count_p1": trace.get("samples_count_p1"),
        "samples_count_p2": trace.get("samples_count_p2"),
        "anchors_ready": trace.get("anchors_ready"),
    }


def compare_decisions(
    legacy_trace: Mapping[str, Any] | None,
    shadow_trace: Mapping[str, Any] | None,
) -> Optional[Dict[str, Any]]:
    """Return divergence info if the legacy and shadow decisions differ."""
    legacy_norm = to_legacy_trace(legacy_trace)
    shadow_norm = to_legacy_trace(shadow_trace)

    legacy_decision = legacy_norm.get("decision")
    shadow_decision = shadow_norm.get("decision")
    if not legacy_decision or not shadow_decision:
        return None
    if legacy_decision == shadow_decision:
        return None

    return {
        "legacy": legacy_decision,
        "shadow": shadow_decision,
        "gap": shadow_norm.get("gap"),
        "mix_h1": shadow_norm.get("mix_h1"),
        "mix_h2": shadow_norm.get("mix_h2"),
    }


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
