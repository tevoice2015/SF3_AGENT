from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from types import MappingProxyType

from sf3_agent.policy.actions import resolve_action_sequence
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent.runtime.frame_pipeline import HUDProcessor
from sf3_agent.runtime.loop_pipeline import VisionPipeline
from sf3_agent.runtime.rounds import RoundGate
from sf3_agent.ports.identity import IdentityTrackerPort
from sf3_agent.ports.vision import Detector as VisionDetector, FrameCapture

Rect = Tuple[int, int, int, int]


def _gate_allows_actions(
    mode: str,
    *,
    has_assignments: bool,
    locked: bool,
    anchors_ready: bool,
) -> bool:
    gate = (mode or "locked").lower()
    if gate == "any_assignment":
        return bool(has_assignments)
    if gate == "anchors_ready":
        return bool(has_assignments and anchors_ready)
    return bool(has_assignments and locked)


@dataclass
class RLRuntime:
    capture: FrameCapture
    detector: VisionDetector
    tracker: IdentityTrackerPort
    tracker_shadow: Any
    projectile_tracker: Any
    hud_processor: HUDProcessor
    face_hist_fn: Any
    controller: InputAdapter
    cfg: Any
    proj_classes: Iterable[str]
    i_am_p1: bool
    round_gate: RoundGate = field(init=False)
    pipeline: VisionPipeline = field(init=False)

    def __post_init__(self) -> None:
        self.round_gate = RoundGate(self.cfg.round_gate_config)
        self.pipeline = VisionPipeline(
            capture=self.capture,
            hud_processor=self.hud_processor,
            face_hist_fn=self.face_hist_fn,
            detector=self.detector,
            tracker=self.tracker,
            tracker_shadow=self.tracker_shadow,
            projectile_tracker=self.projectile_tracker,
            cfg=self.cfg,
            proj_classes=self.proj_classes,
            round_gate=self.round_gate,
        )
        self._frame_idx = 0
        self._last_output = None
        self._last_state_bundle = None
        self._policy_ctx: Optional[PolicyContext] = None
        self._gate_allowed = False
        self._gate_reasons: List[str] = ["not_initialized"]
        self._gate_extras: Dict[str, Any] = {}
        self._last_action: Optional[str] = None
        self._feature_set: Optional[str] = None

    def add_pipeline_hook(self, hook) -> None:
        self.pipeline.add_hook(hook)

    def reset_round(self) -> None:
        self.round_gate = RoundGate(self.cfg.round_gate_config)
        self.pipeline.round_gate = self.round_gate
        self._frame_idx = 0
        self._last_output = None
        self._last_state_bundle = None
        self._policy_ctx = None
        self._gate_allowed = False
        self._gate_reasons = ["reset_round"]
        self._gate_extras = {}
        self._last_action = None

        reset_fn = getattr(self.tracker, "reset_round", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:
                pass

    def tick(self, *, timestamp: Optional[float] = None) -> None:
        ts = timestamp if timestamp is not None else time.time()
        self._frame_idx += 1

        output = self.pipeline.run(
            frame_idx=self._frame_idx,
            timestamp=ts,
            shadow_divergence_count=0,
        )
        self._last_output = output
        state_bundle = output.state_bundle
        self._last_state_bundle = state_bundle
        state = state_bundle.state

        self.controller.game_state = state
        self.controller.observation = state_bundle.observation

        policy_ctx = PolicyContext(
            state=state,
            observation=state_bundle.observation,
            extras=state_bundle.identity_extras,
        )

        extractor = getattr(policy_ctx, "feature_extractor", None)
        feature_set = getattr(extractor, "feature_set", None) if extractor else None
        if feature_set is not None:
            object.__setattr__(policy_ctx, "feature_set", feature_set)
            state_bundle.identity_extras.setdefault("feature_set", feature_set)
            self._feature_set = feature_set

        self._policy_ctx = policy_ctx

        detection = output.detection
        tracking_artifacts = output.tracking

        identity_trace_src = getattr(tracking_artifacts, "identity_trace", None)
        identity_trace_raw = (
            dict(identity_trace_src) if isinstance(identity_trace_src, Mapping) else {}
        )
        legacy_trace_src = getattr(tracking_artifacts, "legacy_trace_norm", None)
        legacy_trace_norm = (
            dict(legacy_trace_src) if isinstance(legacy_trace_src, Mapping) else {}
        )

        has_assignments = bool(
            tracking_artifacts.bbox_p1 and tracking_artifacts.bbox_p2
        )
        locked_flag = bool(legacy_trace_norm.get("locked")) or bool(
            state.tracking.ready
        )
        anchors_ready_flag = bool(identity_trace_raw.get("anchors_ready"))
        if not anchors_ready_flag:
            anchors_ready_flag = bool(legacy_trace_norm.get("anchors_ready"))

        gate_mode = getattr(self.cfg, "identity_actions_gate", "locked")
        gate_mode_norm = (gate_mode or "locked").lower()
        gate_allows = _gate_allows_actions(
            gate_mode,
            has_assignments=has_assignments,
            locked=locked_flag,
            anchors_ready=anchors_ready_flag,
        )

        tracker_ready_flag = bool(getattr(tracking_artifacts, "tracker_ready", False))
        sampling_ready_flag = bool(getattr(output, "sampling_ready", True))
        freeze_active = bool(
            identity_trace_raw.get("freeze")
            or legacy_trace_norm.get("freeze_mode")
            or state.tracking.identity_freeze
        )
        cooldown_raw = identity_trace_raw.get("cooldown_remaining")
        cooldown_active = False
        if isinstance(cooldown_raw, (int, float)):
            cooldown_active = float(cooldown_raw) > 0.0
        else:
            cooldown_norm = legacy_trace_norm.get("cooldown_left")
            if isinstance(cooldown_norm, (int, float)):
                cooldown_active = float(cooldown_norm) > 0.0

        confidence_threshold = getattr(
            self.cfg, "identity_confidence_gate_threshold", None
        )
        if confidence_threshold is None:
            tracker_cfg = getattr(self.tracker, "cfg", None)
            confidence_threshold = getattr(tracker_cfg, "min_confidence", None)

        identity_confidence = state.tracking.identity_confidence
        low_confidence = (
            confidence_threshold is not None
            and identity_confidence is not None
            and identity_confidence < float(confidence_threshold)
        )

        missing_detections = detection.fighter_pair is None

        gating_reasons: List[str] = []
        if not state.tracking.inited:
            gating_reasons.append("identity_not_inited")
        if state.tracking.inited and not state.tracking.palette_locked:
            gating_reasons.append("identity_palette_unlocked")
        if not gate_allows:
            if gate_mode_norm == "locked" and not locked_flag:
                gating_reasons.append("identity_not_locked")
            elif gate_mode_norm == "anchors_ready" and not anchors_ready_flag:
                gating_reasons.append("anchors_not_ready")
            elif gate_mode_norm == "any_assignment" and not has_assignments:
                gating_reasons.append("missing_assignments")
            else:
                gating_reasons.append("actions_gate_blocked")
        if not tracker_ready_flag:
            gating_reasons.append("tracker_not_ready")
        if not sampling_ready_flag:
            if getattr(output, "round_just_started", False):
                gating_reasons.append("round_start_warmup")
            else:
                gating_reasons.append("round_warmup")
        if freeze_active:
            gating_reasons.append("identity_freeze")
        if cooldown_active:
            gating_reasons.append("identity_cooldown")
        if low_confidence:
            gating_reasons.append("low_confidence")
        if missing_detections:
            gating_reasons.append("missing_detections")

        actions_allowed = len(gating_reasons) == 0

        gate_extras: Dict[str, Any] = {
            "actions_gate_mode": gate_mode_norm,
            "actions_gate_allowed": actions_allowed,
            "actions_gate_reasons": list(gating_reasons),
            "actions_gate_action": None,
            "actions_gate_has_assignments": has_assignments,
            "actions_gate_locked": locked_flag,
            "actions_gate_anchors_ready": anchors_ready_flag,
            "actions_gate_tracker_ready": tracker_ready_flag,
            "actions_gate_sampling_ready": sampling_ready_flag,
            "actions_gate_freeze": freeze_active,
            "actions_gate_cooldown": cooldown_active,
            "actions_gate_confidence": identity_confidence,
            "actions_gate_confidence_threshold": confidence_threshold,
            "actions_gate_missing_detections": missing_detections,
            "valid_for_ml": actions_allowed,
        }

        state_bundle.identity_extras.update(gate_extras)
        object.__setattr__(
            state_bundle.state,
            "extras",
            MappingProxyType(dict(state_bundle.identity_extras)),
        )
        object.__setattr__(state_bundle.state, "_telemetry_cache", None)

        self._gate_allowed = actions_allowed
        self._gate_reasons = gating_reasons
        self._gate_extras = gate_extras
        self._last_action = None

    def actions_allowed(self) -> Tuple[bool, List[str]]:
        return self._gate_allowed, list(self._gate_reasons)

    def play_action(self, sequence: Sequence[Tuple[List[str], int]] | str) -> None:
        if isinstance(sequence, str):
            seq = resolve_action_sequence(sequence, facing_right=self.facing_right())
        else:
            seq = list(sequence)
        self.controller.play_action(seq)

    def play_idle(self) -> None:
        self.play_action("IDLE")
        self.record_action("IDLE")

    def state(self):
        if self._last_state_bundle is None:
            return None
        return self._last_state_bundle.state

    def state_bundle(self):
        return self._last_state_bundle

    def policy_context(self) -> Optional[PolicyContext]:
        return self._policy_ctx

    def pipeline_output(self):
        return self._last_output

    def frame_index(self) -> int:
        return self._frame_idx

    def round_done(self) -> bool:
        state = self.state()
        if state is None:
            return False
        hud = getattr(state, "hud", None)
        if hud is None:
            return False
        try:
            return hud.hp_p1 <= 0.0 or hud.hp_p2 <= 0.0
        except AttributeError:
            return False

    def facing_right(self) -> bool:
        state = self.state()
        if state is None:
            return True
        tracking = getattr(state, "tracking", None)
        if tracking is None:
            return True
        me = tracking.cxcywh_p1 if self.i_am_p1 else tracking.cxcywh_p2
        opp = tracking.cxcywh_p2 if self.i_am_p1 else tracking.cxcywh_p1
        if me is None or opp is None:
            return True
        return opp[0] > me[0]

    def record_action(self, action_name: Optional[str]) -> None:
        self._last_action = action_name
        if self._last_state_bundle is None:
            return
        if action_name is None:
            return
        self._last_state_bundle.identity_extras["actions_gate_action"] = action_name
        state = self._last_state_bundle.state
        extras = state.extras
        if extras is not None:
            extras_dict = dict(extras)
            extras_dict["actions_gate_action"] = action_name
            object.__setattr__(state, "extras", MappingProxyType(extras_dict))
            object.__setattr__(state, "_telemetry_cache", None)

    def last_policy_time_ms(self) -> float:
        return 0.0
