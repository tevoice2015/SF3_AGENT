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
    mix_h1: float = 0.4
    mix_h2: float = 0.8

    def resolve(self, det_left, det_right, *_args, **_kwargs):
        decision = self.decision
        debug = {"decision": decision, "mix_h1": self.mix_h1, "mix_h2": self.mix_h2}
        if decision == "h2":
            return det_right, det_left, debug
        return det_left, det_right, debug


def _make_tracker() -> tuple[IdentityTrackerV2, StubResolver]:
    cfg = IdentityConfig(
        freeze_iou_soft=0.3,
        freeze_iou_hard=0.55,
        id_cooldown_frames=3,
        signature_cache_size=8,
    )
    resolver = StubResolver()
    tracker = IdentityTrackerV2(cfg=cfg, resolver=resolver)  # type: ignore[arg-type]
    part = SignaturePart(
        sv_median=(0.5, 0.5),
        bgr_median=(15.0, 20.0, 25.0),
        hist_h=(1.0,),
        dominant_h_bin=0,
    )
    signature = ColorSignature(parts={"torso": part})
    tracker.reset_round()
    tracker._signatures = {"p1": signature, "p2": signature}  # type: ignore[assignment]
    return tracker, resolver


def test_crossing_during_cooldown_keeps_assignment() -> None:
    tracker, resolver = _make_tracker()

    left_start = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 1}
    right_start = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 2}

    resolver.decision = "h1"
    tracker.process_frame(
        frame_id=1,
        det_left=left_start,
        det_right=right_start,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )
    assert tracker.runtime.decision == "h1"

    # Fighters cross paths; resolver prefers swapping (h2)
    cross_left = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 3}
    cross_right = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 4}
    resolver.decision = "h2"
    resolver.mix_h1 = 0.2
    resolver.mix_h2 = 0.6
    tracker.process_frame(
        frame_id=2,
        det_left=cross_left,
        det_right=cross_right,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )
    assert tracker.runtime.decision == "h2"
    assert tracker.runtime.cooldown_left == tracker.cfg.id_cooldown_frames

    # While cooldown is active, try to swap back - should be prevented
    resolver.decision = "h1"
    resolver.mix_h1 = 0.2
    resolver.mix_h2 = 0.6
    tracker.process_frame(
        frame_id=3,
        det_left=left_start,
        det_right=right_start,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )

    assert tracker.runtime.decision == "h1"
    assert tracker.runtime.flips_prevented == 0
    assert tracker.runtime.cooldown_left == tracker.cfg.id_cooldown_frames
    assert tracker.runtime.last_trace.get("assign_source") == "resolve"
    assert tracker.runtime.p1_bbox == cross_right["bbox"]
    assert tracker.runtime.p2_bbox == cross_left["bbox"]
