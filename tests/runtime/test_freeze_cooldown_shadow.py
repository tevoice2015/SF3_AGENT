from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

try:
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.signature import ColorSignature, SignaturePart
    from sf3_agent.identity.tracker_v2 import IdentityTrackerV2
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.signature import ColorSignature, SignaturePart
    from sf3_agent.identity.tracker_v2 import IdentityTrackerV2


@dataclass
class StubResolver:
    decision: str = "h1"
    mix_h1: float = 1.0
    mix_h2: float = 2.0

    def resolve(self, det_left, det_right, *_args, **_kwargs):
        decision = self.decision
        debug = {"decision": decision, "mix_h1": self.mix_h1, "mix_h2": self.mix_h2}
        if decision == "h2":
            return det_right, det_left, debug
        return det_left, det_right, debug


def _make_tracker() -> tuple[IdentityTrackerV2, dict[str, ColorSignature]]:
    cfg = IdentityConfig(
        freeze_iou_soft=0.3,
        freeze_iou_hard=0.6,
        id_cooldown_frames=3,
        signature_cache_size=8,
    )
    resolver = StubResolver()
    tracker = IdentityTrackerV2(cfg=cfg, resolver=resolver)  # type: ignore[arg-type]

    part = SignaturePart(
        sv_median=(0.5, 0.5),
        bgr_median=(10.0, 10.0, 10.0),
        hist_h=(1.0,),
        dominant_h_bin=0,
    )
    signature = ColorSignature(parts={"torso": part})
    signatures = {"p1": signature, "p2": signature}
    tracker._signatures = signatures  # type: ignore[assignment]
    return tracker, signatures
    return tracker, signatures


def test_hard_freeze_bootstrap_accepts_assignment() -> None:
    tracker, signatures = _make_tracker()
    tracker.reset_round()
    tracker._signatures = signatures  # type: ignore[assignment]
    resolver: StubResolver = tracker.resolver  # type: ignore[assignment]
    resolver.decision = "h2"

    det = {"bbox": (10.0, 10.0, 40.0, 40.0), "det_id": 1}
    tracker.process_frame(
        frame_id=1,
        det_left=det,
        det_right=det,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    assert tracker.runtime.freeze_mode == "hard"
    assert tracker.runtime.decision == "h2"
    assert tracker.runtime.p1_bbox == (10.0, 10.0, 40.0, 40.0)
    assert tracker.runtime.p2_bbox == (10.0, 10.0, 40.0, 40.0)
    assert tracker.runtime.last_trace.get("assign_source") == "bootstrap"


def test_soft_freeze_prevents_swap_but_updates_boxes() -> None:
    tracker, signatures = _make_tracker()
    tracker.reset_round()
    tracker._signatures = signatures  # type: ignore[assignment]
    resolver: StubResolver = tracker.resolver  # type: ignore[assignment]

    baseline_left = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 10}
    baseline_right = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 11}
    resolver.decision = "h1"
    tracker.process_frame(
        frame_id=1,
        det_left=baseline_left,
        det_right=baseline_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    det_left = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 12}
    det_right = {"bbox": (15.0, 0.0, 30.0, 30.0), "det_id": 13}
    resolver.decision = "h2"
    tracker.process_frame(
        frame_id=2,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    assert tracker.runtime.freeze_mode == "soft"
    assert tracker.runtime.decision == "keep"
    assert tracker.runtime.p1_bbox == baseline_left["bbox"]
    assert tracker.runtime.p2_bbox == baseline_right["bbox"]
    assert tracker.runtime.last_trace.get("assign_source") == "keep_freeze_soft"


def test_cooldown_blocks_flip_and_counts_prevention() -> None:
    tracker, signatures = _make_tracker()
    tracker.reset_round()
    tracker._signatures = signatures  # type: ignore[assignment]
    resolver: StubResolver = tracker.resolver  # type: ignore[assignment]

    det_left = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 20}
    det_right = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 21}

    resolver.decision = "h1"
    tracker.process_frame(
        frame_id=1,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    resolver.decision = "h2"
    tracker.process_frame(
        frame_id=2,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )
    assert tracker.runtime.decision == "h2"
    assert tracker.runtime.cooldown_left == tracker.cfg.id_cooldown_frames

    resolver.decision = "h1"
    tracker.process_frame(
        frame_id=3,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    assert tracker.runtime.decision == "keep"
    assert tracker.runtime.flips_prevented == 1
    assert tracker.runtime.cooldown_left < tracker.cfg.id_cooldown_frames
    assert tracker.runtime.last_trace.get("assign_source") == "keep_cooldown"


def test_resolver_assignment_without_guards_applies() -> None:
    tracker, signatures = _make_tracker()
    tracker.reset_round()
    tracker._signatures = signatures  # type: ignore[assignment]
    resolver: StubResolver = tracker.resolver  # type: ignore[assignment]

    det_left = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 30}
    det_right = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 31}

    resolver.decision = "h1"
    tracker.process_frame(
        frame_id=1,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    resolver.decision = "h2"
    resolver.mix_h1 = 0.70
    resolver.mix_h2 = 0.60

    tracker.process_frame(
        frame_id=2,
        det_left=det_left,
        det_right=det_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    assert tracker.runtime.decision == "h2"
    assert tracker.runtime.flips_prevented == 0
    assert tracker.runtime.last_trace.get("assign_source") == "resolve"
