from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

try:
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.signature import ColorSignature, SignaturePart
    from sf3_agent.identity.tracker_v2 import IdentityTrackerV2
    from sf3_agent.runtime.settings.loader import load_settings
except ModuleNotFoundError:  # pragma: no cover - fallback for direct test invocation
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.signature import ColorSignature, SignaturePart
    from sf3_agent.identity.tracker_v2 import IdentityTrackerV2
    from sf3_agent.runtime.settings.loader import load_settings


@dataclass
class StubResolver:
    decision: str = "h1"

    def resolve(self, det_left, det_right, *_args, **_kwargs):
        decision = self.decision
        debug = {"decision": decision, "mix_h1": 0.8, "mix_h2": 1.2}
        if decision == "h2":
            return det_right, det_left, debug
        return det_left, det_right, debug


def _build_identity_cfg(settings_identity) -> IdentityConfig:
    return IdentityConfig(
        anchor_min_samples=settings_identity.anchor_samples_min,
        anchor_max_samples=settings_identity.anchor_samples_max,
        anchor_min_conf=settings_identity.anchor_min_conf,
        anchor_max_iou=settings_identity.anchor_max_iou,
        jump_thresh=settings_identity.jump_thresh,
        u_delta=settings_identity.u_delta,
        color_part_weights=tuple(settings_identity.color_part_weights),
        id_w_color=settings_identity.id_w_color,
        id_w_shape=settings_identity.id_w_shape,
        id_cooldown_frames=settings_identity.id_cooldown_frames,
        signature_cache_size=settings_identity.signature_cache_size,
        freeze_iou_soft=settings_identity.freeze_iou_soft,
        freeze_iou_hard=settings_identity.freeze_iou_hard,
        missing_part_penalty=settings_identity.missing_part_penalty,
        strict_policy=settings_identity.strict_policy,
        side_bias=settings_identity.side_bias,
    )


def _make_signature() -> dict[str, ColorSignature]:
    part = SignaturePart(
        sv_median=(0.4, 0.6),
        bgr_median=(12.0, 18.0, 22.0),
        hist_h=(1.0,),
        dominant_h_bin=0,
    )
    signature = ColorSignature(parts={"torso": part})
    return {"p1": signature, "p2": signature}


def test_bench_debug_profile_uses_v2_tracker_flow() -> None:
    settings = load_settings(profile="bench_debug")
    assert settings.identity_backend == "v2"
    assert settings.identity.actions_gate == "any_assignment"
    assert settings.identity.id_cooldown_frames == 10
    assert settings.identity.freeze_iou_soft == 0.50
    assert settings.identity.freeze_iou_hard == 0.72
    assert settings.identity.side_bias == 0.08

    identity_cfg = _build_identity_cfg(settings.identity)
    resolver = StubResolver()
    tracker = IdentityTrackerV2(cfg=identity_cfg, resolver=resolver)  # type: ignore[arg-type]

    signatures = _make_signature()
    tracker.reset_round()
    tracker._signatures = signatures  # type: ignore[assignment]

    det_static = {"bbox": (10.0, 10.0, 40.0, 40.0), "det_id": 1}

    resolver.decision = "h2"
    tracker.process_frame(
        frame_id=1,
        det_left=det_static,
        det_right=det_static,
        frame_width=128.0,
        frame_height=128.0,
        sampling_enabled=False,
    )
    assert tracker.runtime.freeze_mode == "hard"
    assert tracker.runtime.decision == "h2"
    assert tracker.runtime.last_trace.get("assign_source") == "bootstrap"

    det_left = {"bbox": (0.0, 0.0, 30.0, 30.0), "det_id": 10}
    det_right = {"bbox": (60.0, 0.0, 30.0, 30.0), "det_id": 11}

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
    assert tracker.runtime.cooldown_left == identity_cfg.id_cooldown_frames
    assert tracker.runtime.last_trace.get("assign_source") == "resolve"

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
    assert tracker.runtime.cooldown_left < identity_cfg.id_cooldown_frames
    assert tracker.runtime.last_trace.get("assign_source") == "keep_cooldown"
