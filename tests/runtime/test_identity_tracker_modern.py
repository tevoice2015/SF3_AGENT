from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence, Tuple, TypedDict

import numpy as np
from numpy.typing import NDArray

try:
    from sf3_agent.runtime.tracking.legacy_identity import (
        IdentityTrackerConfig,
        LegacyIdentityTracker,
    )
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.runtime.tracking.legacy_identity import (
        IdentityTrackerConfig,
        LegacyIdentityTracker,
    )


Color = Tuple[int, int, int]


class DetectionDict(TypedDict):
    bb: Tuple[int, int, int, int]
    conf: float


def _make_frame(
    width: int,
    height: int,
    dets: Sequence[DetectionDict],
    colors: Sequence[Color],
) -> NDArray[np.uint8]:
    frame: NDArray[np.uint8] = np.zeros((height, width, 3), dtype=np.uint8)
    for det, color in zip(dets, colors):
        x, y, w, h = det["bb"]
        frame[y : y + h, x : x + w] = np.array(color, dtype=np.uint8)
    return frame


def _update(
    tracker: LegacyIdentityTracker,
    frame: NDArray[np.uint8],
    dets: Sequence[DetectionDict],
) -> None:
    tracker.update(frame, dets, None, None)


def _base_config(**overrides: float | int) -> IdentityTrackerConfig:
    return IdentityTrackerConfig(
        assoc_alpha=float(overrides.get("assoc_alpha", 0.35)),
        assoc_beta=float(overrides.get("assoc_beta", 0.25)),
        assoc_gamma=float(overrides.get("assoc_gamma", 0.40)),
        freeze_iou=float(overrides.get("freeze_iou", 0.85)),
        freeze_frames=int(overrides.get("freeze_frames", 4)),
        cooldown_frames=int(overrides.get("cooldown_frames", 6)),
        flip_guard_frames=int(overrides.get("flip_guard_frames", 4)),
        hist_bins=int(overrides.get("hist_bins", 8)),
        ema_tau=float(overrides.get("ema_tau", 6.0)),
        ttl_frames=int(overrides.get("ttl_frames", 60)),
        round_start_grace=int(overrides.get("round_start_grace", 2)),
        min_confidence=float(overrides.get("min_confidence", 0.0)),
    )


def test_assignment_prefers_seed_side() -> None:
    cfg = _base_config(round_start_grace=0)
    tracker = LegacyIdentityTracker(cfg)
    tracker.set_perspective(True)

    dets: list[DetectionDict] = [
        {"bb": (40, 90, 50, 80), "conf": 0.9},
        {"bb": (260, 92, 50, 80), "conf": 0.9},
    ]
    frame = _make_frame(384, 224, dets, [(0, 0, 255), (255, 0, 0)])

    _update(tracker, frame, dets)

    assert tracker.bb_p1 == dets[0]["bb"]
    assert tracker.bb_p2 == dets[1]["bb"]
    assert tracker.last_trace["decision"] == "keep"


def test_swap_blocked_then_allowed_after_grace() -> None:
    cfg = _base_config(round_start_grace=2, cooldown_frames=4, flip_guard_frames=3)
    tracker = LegacyIdentityTracker(cfg)
    tracker.set_perspective(True)

    base: list[DetectionDict] = [
        {"bb": (30, 100, 50, 80), "conf": 0.95},
        {"bb": (270, 104, 50, 80), "conf": 0.95},
    ]
    frame_a = _make_frame(384, 224, base, [(0, 255, 0), (255, 0, 255)])
    _update(tracker, frame_a, base)

    swapped: list[DetectionDict] = [
        {"bb": (260, 102, 50, 80), "conf": 0.95},
        {"bb": (40, 100, 50, 80), "conf": 0.95},
    ]
    frame_b = _make_frame(384, 224, swapped, [(0, 200, 200), (200, 200, 0)])

    _update(tracker, frame_b, swapped)
    assert tracker.last_trace["decision"].startswith("swap_blocked")

    _update(tracker, frame_b, swapped)
    assert tracker.last_trace["decision"] == "swap"

    assigned = {tracker.bb_p1, tracker.bb_p2}
    expected = {swapped[0]["bb"], swapped[1]["bb"]}
    assert assigned == expected

    # Tracker keeps P1 on the left-most fighter after the swap.
    leftmost = min(expected, key=lambda bb: bb[0])
    rightmost = max(expected, key=lambda bb: bb[0])
    assert tracker.bb_p1 == leftmost
    assert tracker.bb_p2 == rightmost


def test_freeze_keeps_assignment_when_iou_high() -> None:
    cfg = _base_config(freeze_iou=0.8, freeze_frames=3, round_start_grace=0)
    tracker = LegacyIdentityTracker(cfg)
    tracker.set_perspective(True)

    dets: list[DetectionDict] = [
        {"bb": (60, 100, 40, 70), "conf": 0.95},
        {"bb": (280, 104, 40, 70), "conf": 0.95},
    ]
    frame = _make_frame(384, 224, dets, [(0, 0, 200), (200, 0, 0)])
    _update(tracker, frame, dets)

    jitter: list[DetectionDict] = [
        {"bb": (62, 102, 40, 70), "conf": 0.95},
        {"bb": (278, 106, 40, 70), "conf": 0.95},
    ]
    frame_j = _make_frame(384, 224, jitter, [(0, 0, 180), (180, 0, 0)])
    _update(tracker, frame_j, jitter)
    assert tracker.last_trace["decision"] == "keep"

    _update(tracker, frame_j, jitter)
    decision = tracker.last_trace["decision"]
    assert decision in ("keep", "freeze_keep")
    assert tracker.bb_p1 == jitter[0]["bb"]
    assert tracker.bb_p2 == jitter[1]["bb"]


def test_telemetry_reports_cost_statistics() -> None:
    cfg = _base_config(round_start_grace=0, assoc_beta=0.0, assoc_gamma=0.6)
    tracker = LegacyIdentityTracker(cfg)
    tracker.set_perspective(True)

    base: list[DetectionDict] = [
        {"bb": (50, 110, 46, 70), "conf": 0.9},
        {"bb": (255, 108, 46, 72), "conf": 0.9},
    ]
    frame_a = _make_frame(384, 224, base, [(0, 180, 80), (180, 80, 0)])
    for _ in range(4):
        _update(tracker, frame_a, base)

    cross: list[DetectionDict] = [
        {"bb": (250, 108, 46, 72), "conf": 0.9},
        {"bb": (60, 110, 46, 70), "conf": 0.9},
    ]
    frame_b = _make_frame(384, 224, cross, [(0, 160, 60), (160, 60, 0)])
    for _ in range(12):
        _update(tracker, frame_b, cross)
        if tracker.last_trace["decision"] == "swap":
            break

    trace = tracker.last_trace
    assert trace["decision"] == "swap"
    assert "cost_matrix" in trace
    assert "gap_p50" in trace
    assert "gap_p95" in trace
    assert "swap_count" in trace
