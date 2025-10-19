from __future__ import annotations

from pathlib import Path
import sys

try:
    from sf3_agent.runtime.tracking.legacy_telemetry_adapter import to_legacy_trace
except ModuleNotFoundError:  # pragma: no cover - fallback for direct test invocation
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.runtime.tracking.legacy_telemetry_adapter import to_legacy_trace


def test_to_legacy_trace_returns_expected_keys() -> None:
    raw_trace = {
        "decision": "h2",
        "mix_h1": 1.2,
        "mix_h2": 0.8,
        "strict_mode": True,
        "locked": False,
        "cooldown_left": 3,
        "freeze_mode": "soft",
        "iou_last": 0.42,
        "flips_prevented": 2,
        "samples_count_p1": 5,
        "samples_count_p2": 4,
        "anchors_ready": True,
        "flip_guard_reason": "keep_cooldown",
    }

    normalized = to_legacy_trace(raw_trace)

    expected_keys = {
        "decision",
        "mix_h1",
        "mix_h2",
        "gap",
        "strict_mode",
        "locked",
        "cooldown_left",
        "freeze_mode",
        "iou_last",
        "flips_prevented",
        "samples_count_p1",
        "samples_count_p2",
        "anchors_ready",
        "delta_color",
        "missing_h1",
        "missing_h2",
        "flip_guard_reason",
    }

    for key in expected_keys:
        assert key in normalized

    assert normalized["decision"] == "h2"
    assert normalized["freeze_mode"] == "soft"
    assert normalized["samples_count_p1"] == 5
    assert normalized["samples_count_p2"] == 4
    assert normalized["anchors_ready"] is True
