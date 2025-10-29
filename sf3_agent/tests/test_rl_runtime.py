from __future__ import annotations

from types import SimpleNamespace
from typing import List

import numpy as np

from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent.runtime.main_loop import LoopConfig
from sf3_agent.runtime.rl_runtime import RLRuntime
from sf3_agent.runtime.rounds import RoundGateConfig
from sf3_agent.runtime.loop_pipeline import (
    PipelineOutput,
    CaptureResult,
    FaceHistograms,
    DetectionArtifacts,
    TrackingArtifacts,
)
from sf3_agent.runtime.frame_pipeline import HUDProcessingResult, build_state_bundle
from sf3_agent.runtime.game_state import HUDSnapshot, DetectionSnapshot
from sf3_agent.state import Det, TrackingSnapshot


def _make_hud_snapshot() -> HUDSnapshot:
    return HUDSnapshot(
        hp_p1=100.0,
        hp_p2=100.0,
        meter_p1=10.0,
        meter_p2=20.0,
        meter_raw_p1=10.0,
        meter_raw_p2=20.0,
        meter_presence_p1=(1, 1, 1),
        meter_presence_p2=(1, 1, 1),
        stock_ge1_p1=True,
        stock_ge1_p2=False,
        hp_drop_p1=0.0,
        hp_drop_p2=0.0,
        meter_gain_p1=0.0,
        meter_gain_p2=0.0,
        recent_hit_on_p1=False,
        recent_hit_on_p2=False,
    )


def _make_pipeline_output(cfg: LoopConfig, *, anchors_ready: bool) -> PipelineOutput:
    hud_snapshot = _make_hud_snapshot()
    zeros = np.zeros((1, 1, 3), dtype=np.uint8)
    hud_result = HUDProcessingResult(
        hud_snapshot=hud_snapshot,
        roi_hp_p1=zeros,
        roi_hp_p2=zeros,
        roi_meter_p1=zeros,
        roi_meter_p2=zeros,
        roi_digit_p1=zeros,
        roi_digit_p2=zeros,
        meter_presence_p1=(1, 1, 1),
        meter_presence_p2=(1, 1, 1),
    )

    detection_snapshot = DetectionSnapshot(
        fighters=tuple([((0, 0, 10, 10), 0.9), ((20, 0, 10, 10), 0.85)]),
        all_objects=tuple(
            [
                {"cls": "fighter", "bb": (0, 0, 10, 10), "conf": 0.9},
                {"cls": "fighter", "bb": (20, 0, 10, 10), "conf": 0.85},
            ]
        ),
        projectile_candidates=tuple(),
        projectile_tracks=tuple(),
        projectile_classes=frozenset({"projectile"}),
    )

    detection = DetectionArtifacts(
        snapshot=detection_snapshot,
        domain_dets=[
            Det(id=1, cls="fighter", xyxy=(0, 0, 10, 10), conf=0.9),
            Det(id=2, cls="fighter", xyxy=(20, 0, 10, 10), conf=0.85),
        ],
        fighter_pair=(
            {"bb": (0, 0, 10, 10), "conf": 0.9, "cls": "fighter"},
            {"bb": (20, 0, 10, 10), "conf": 0.85, "cls": "fighter"},
        ),
        dets=[((0, 0, 10, 10), 0.9), ((20, 0, 10, 10), 0.85)],
        dets_all=[
            {"cls": "fighter", "bb": (0, 0, 10, 10), "conf": 0.9},
            {"cls": "fighter", "bb": (20, 0, 10, 10), "conf": 0.85},
        ],
        proj_dets=[],
        detect_time_ms=1.0,
    )

    tracking_snapshot = TrackingSnapshot(
        frame_idx=1, tracks=(), lost_ids=None, new_ids=None
    )
    identity_trace = {
        "decision": "keep",
        "anchors_ready": anchors_ready,
        "freeze": False,
        "identity_confidence": 0.9,
    }
    tracking = TrackingArtifacts(
        domain_snapshot=tracking_snapshot,
        identity_trace=identity_trace,
        legacy_trace_norm={
            "decision": "keep",
            "locked": True,
            "anchors_ready": anchors_ready,
        },
        bbox_p1=(0, 0, 10, 10),
        bbox_p2=(20, 0, 10, 10),
        inited=True,
        tracker_ready=True,
        palette_locked=True,
        tracking_time_ms=1.5,
    )

    bundle = build_state_bundle(
        frame_index=1,
        timestamp=0.0,
        base_size=(cfg.base_w, cfg.base_h),
        cfg=cfg,
        hud_result=hud_result,
        detection_snapshot=detection.snapshot,
        domain_dets=detection.domain_dets,
        tracking_snapshot=tracking.domain_snapshot,
        tracker_bbox_p1=tracking.bbox_p1,
        tracker_bbox_p2=tracking.bbox_p2,
        tracker_inited=tracking.inited,
        tracker_ready=tracking.tracker_ready,
        tracker_palette_locked=tracking.palette_locked,
        identity_trace=tracking.identity_trace,
        projectile_tracks=[],
        proj_classes={"projectile"},
        shadow_trace_norm={"decision": "keep"},
        shadow_divergence_count=0,
    )

    vis = np.ones((cfg.base_h, cfg.base_w, 3), dtype=np.uint8) * 255
    capture = CaptureResult(
        frame=vis.copy(),
        vis=vis.copy(),
        width=cfg.base_w,
        height=cfg.base_h,
        resized=False,
    )

    return PipelineOutput(
        frame_index=1,
        timestamp=0.0,
        capture=capture,
        vis=vis.copy(),
        face_hist=FaceHistograms(None, None),
        hud_result=hud_result,
        detection=detection,
        tracking=tracking,
        projectiles=[],
        state_bundle=bundle,
        shadow_trace_norm={"decision": "keep"},
        round_just_started=False,
        sampling_ready=True,
        hud_time_ms=0.0,
        state_time_ms=0.0,
    )


def _stub_pipeline_factory(outputs: List[PipelineOutput]):
    class StubPipeline:
        def __init__(
            self,
            *,
            capture,
            hud_processor,
            face_hist_fn,
            detector,
            tracker,
            tracker_shadow,
            projectile_tracker,
            cfg,
            proj_classes,
            round_gate,
        ):
            self.round_gate = round_gate
            self._outputs = outputs
            self._index = 0
            self._hooks = []

        def add_hook(self, hook):
            self._hooks.append(hook)

        def run(self, frame_idx, timestamp, shadow_divergence_count=0):
            if self._index < len(self._outputs):
                output = self._outputs[self._index]
                self._index += 1
            else:
                output = self._outputs[-1]
            for hook in list(self._hooks):
                try:
                    hook(output)
                except Exception:
                    pass
            return output

    return StubPipeline


def _make_cfg() -> LoopConfig:
    cfg = LoopConfig()
    cfg.base_w = 16
    cfg.base_h = 16
    cfg.debug = False
    cfg.round_gate_config = RoundGateConfig(
        black_luma_threshold=0.0,
        black_ratio_threshold=1.0,
        black_min_frames=0,
        warmup_frames=0,
        first_round_hud_optional=True,
    )
    cfg.identity_actions_gate = "locked"
    cfg.identity_confidence_gate_threshold = 0.5
    return cfg


def _build_runtime(monkeypatch, *, anchors_ready: bool, cfg: LoopConfig) -> RLRuntime:
    outputs = [_make_pipeline_output(cfg, anchors_ready=anchors_ready)]
    stub_cls = _stub_pipeline_factory(outputs)
    monkeypatch.setattr(
        "sf3_agent.runtime.rl_runtime.VisionPipeline",
        stub_cls,
    )

    controller = InputAdapter(None)
    runtime = RLRuntime(
        capture=SimpleNamespace(),
        detector=SimpleNamespace(),
        tracker=SimpleNamespace(reset_round=lambda: None),
        tracker_shadow=None,
        projectile_tracker=None,
        hud_processor=None,
        face_hist_fn=None,
        controller=controller,
        cfg=cfg,
        proj_classes={"projectile"},
        i_am_p1=True,
    )
    return runtime


def test_rl_runtime_tick_produces_context(monkeypatch):
    cfg = _make_cfg()
    runtime = _build_runtime(monkeypatch, anchors_ready=True, cfg=cfg)

    runtime.reset_round()
    runtime.tick()

    ctx = runtime.policy_context()
    assert ctx is not None
    state = runtime.state()
    assert state is not None
    allowed, reasons = runtime.actions_allowed()
    assert isinstance(allowed, bool)
    assert isinstance(reasons, list)


def test_rl_runtime_gating_reacts_to_anchors(monkeypatch):
    cfg = _make_cfg()
    cfg.identity_actions_gate = "anchors_ready"
    runtime = _build_runtime(monkeypatch, anchors_ready=False, cfg=cfg)

    runtime.reset_round()
    runtime.tick()
    allowed, reasons = runtime.actions_allowed()
    assert allowed is False
    assert "anchors_not_ready" in reasons
