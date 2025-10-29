# runtime/main_loop.py
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple, Any, Dict, Optional
import time
import cv2
import os

from sf3_agent.runtime.loop_hooks import EscapeWatcher, RenderInputs, render_debug_frame

from sf3_agent.runtime.frame_pipeline import HUDProcessor
from sf3_agent.runtime.rounds import RoundGateConfig
from sf3_agent.runtime.tracking.legacy_telemetry_adapter import compare_decisions
from sf3_agent.runtime.logging.pipeline_logger import PipelineLogger
from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent import dbg
from sf3_agent.ports.telemetry import TelemetryLogger
from sf3_agent.ports.vision import FrameCapture, Detector as VisionDetector
from sf3_agent.ports.identity import IdentityTrackerPort
from sf3_agent.runtime.rl_runtime import (
    RLRuntime,
    _gate_allows_actions as _gate_allows_actions,
)

__all__ = [
    "LoopConfig",
    "run_loop",
    "RLRuntime",
    "_gate_allows_actions",
]

Rect = Tuple[int, int, int, int]


@dataclass
class LoopConfig:
    base_w: int = 384
    base_h: int = 224
    window_substr: str = "Street Fighter III 3rd Strike"
    # Retratos HUD (para paleta/rostro)
    portrait_p1: Rect = (5, 42, 34, 45)
    portrait_p2: Rect = (348, 42, 377, 45)
    # ROIs de HUD
    roi_hp_p1: Rect = (0, 0, 0, 0)
    roi_hp_p2: Rect = (0, 0, 0, 0)
    roi_meter_p1: Rect = (0, 0, 0, 0)
    roi_meter_p2: Rect = (0, 0, 0, 0)
    roi_meter_digit_p1: Rect = (0, 0, 0, 0)
    roi_meter_digit_p2: Rect = (0, 0, 0, 0)
    # HSV/thresholds (para debug renderer)
    hsv_meter_ranges: Any = None
    thresh_meter_fraction: float = 0.10
    # Hit detection
    hit_thresh: float = 1.7
    hit_window: int = 10
    # Debug
    debug: bool = False
    pipeline_log_path: Optional[str] = None
    metrics_log_every: int = 15
    identity_actions_gate: str = "locked"
    identity_confidence_gate_threshold: Optional[float] = None
    round_gate_config: RoundGateConfig = field(default_factory=RoundGateConfig)


def draw_rect(img, r: Rect, color, thick=2):
    x1, y1, x2, y2 = r
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)


def run_loop(
    capture: FrameCapture,
    *,
    i_am_p1: bool,  # perspectiva de la policy
    detector: VisionDetector,
    tracker: IdentityTrackerPort,
    tracker_shadow=None,
    hud_compute: Dict[str, Any],  # {health, meter, stock_ge1}
    hud_stabilizers: Dict[str, Any],  # {'p1': stab, 'p2': stab}
    face_hist_from_roi_bgr,  # callable(roi_bgr)->hist
    policy_backend=None,  # PolicyBackend o None
    io=None,  # InputIO/InputAdapter o None
    renderer=None,  # DebugRenderer o None
    metrics: Optional[TelemetryLogger] = None,
    projectile_tracker=None,  # ProjectileTracker o None
    stop_on_escape: bool = False,
    cfg: LoopConfig = LoopConfig(),
):
    hud_processor = HUDProcessor(cfg, hud_compute, hud_stabilizers)

    controller: InputAdapter | None = None
    if policy_backend is not None and io is not None:
        attach = getattr(policy_backend, "attach_io", None)
        if callable(attach):
            attach(io)

    if policy_backend is not None:
        getter = getattr(policy_backend, "get_controller", None)
        if callable(getter):
            maybe_controller = getter()
            if isinstance(maybe_controller, InputAdapter):
                controller = maybe_controller

    if controller is None:
        if isinstance(io, InputAdapter):
            controller = io
        else:
            controller = InputAdapter(io) if io is not None else InputAdapter(None)

    if metrics is not None:
        try:
            setattr(controller, "metrics_logger", metrics)
        except Exception:
            pass

    _frame_idx = 0
    env_rate = os.environ.get("SF3_DEBUG_RATE")
    if env_rate is not None:
        try:
            _dbg_rate = int(env_rate)
        except ValueError:
            _dbg_rate = 15
    else:
        _dbg_rate = getattr(cfg, "metrics_log_every", 15)
    _dbg_rate = max(1, int(_dbg_rate or 1))

    proj_classes = {
        s.strip().lower()
        for s in os.environ.get("SF3_PROJECTILE_CLASSES", "projectile,1").split(",")
        if s.strip()
    }

    dbg_verbose = os.environ.get("SF3_DEBUG_VERBOSE", "0") == "1"
    dbg_every = int(os.environ.get("SF3_DEBUG_RATE", "15") or 15)
    dbg_force = os.environ.get("SF3_DEBUG_FORCE", "0") == "1"

    shadow_divergence_count = 0
    shadow_logged = 0
    shadow_log_limit = 5

    runtime = RLRuntime(
        capture=capture,
        detector=detector,
        tracker=tracker,
        tracker_shadow=tracker_shadow,
        projectile_tracker=projectile_tracker,
        hud_processor=hud_processor,
        face_hist_fn=face_hist_from_roi_bgr,
        controller=controller,
        cfg=cfg,
        proj_classes=proj_classes,
        i_am_p1=i_am_p1,
    )
    pipeline_logger: PipelineLogger | None = None
    log_path = getattr(cfg, "pipeline_log_path", None)
    if log_path:
        try:
            pipeline_logger = PipelineLogger(Path(log_path))
            runtime.add_pipeline_hook(pipeline_logger)
        except Exception as exc:
            dbg.warn(
                "pipeline.logger.init_failed",
                path=str(log_path),
                err=str(exc),
            )
            pipeline_logger = None

    escape_watcher = EscapeWatcher(stop_on_escape)
    while True:
        if escape_watcher.should_stop():
            dbg.info("loop.stop", reason="esc_pressed")
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
            return

        runtime.tick()
        _frame_idx = runtime.frame_index()
        pipeline_output = runtime.pipeline_output()
        if pipeline_output is None:
            continue

        telemetry_debug_time_ms = 0.0
        hud_time_ms = float(getattr(pipeline_output, "hud_time_ms", 0.0))
        observation_time_ms = float(getattr(pipeline_output, "state_time_ms", 0.0))
        vis = pipeline_output.vis
        hud_result = pipeline_output.hud_result
        hud_snapshot = hud_result.hud_snapshot

        hp_p1 = hud_snapshot.hp_p1
        hp_p2 = hud_snapshot.hp_p2
        meter_p1 = hud_snapshot.meter_p1
        meter_p2 = hud_snapshot.meter_p2
        stock_ge1_p1 = hud_snapshot.stock_ge1_p1
        stock_ge1_p2 = hud_snapshot.stock_ge1_p2
        hp_drop_p1 = hud_snapshot.hp_drop_p1
        hp_drop_p2 = hud_snapshot.hp_drop_p2
        mtr_gain_p1 = hud_snapshot.meter_gain_p1
        mtr_gain_p2 = hud_snapshot.meter_gain_p2
        roi_m1 = hud_result.roi_meter_p1
        roi_m2 = hud_result.roi_meter_p2

        detection = pipeline_output.detection
        dets = detection.dets
        dets_all = detection.dets_all

        if (
            dbg_verbose
            or dbg_force
            or (
                _frame_idx % max(1, dbg_every) == 0
                and os.environ.get("SF3_DEBUG_CLASSES", "0") == "1"
            )
        ):
            _dbg_timer_t0 = time.perf_counter()
            try:
                classes_seen: Dict[str, int] = {}
                for entry in dets_all:
                    cls_name = str(entry.get("cls", "")).lower()
                    classes_seen[cls_name] = classes_seen.get(cls_name, 0) + 1
                dbg.cat("classes").log(
                    {
                        "frame": _frame_idx,
                        "classes": classes_seen,
                        "filter": sorted(list(proj_classes)),
                    }
                )
                dbg.cat("classes").debug(
                    {
                        "top3": [
                            {k: d.get(k) for k in ("cls", "cls_id", "conf", "bb")}
                            for d in dets_all[:3]
                        ]
                    }
                )
            except Exception as _e:
                dbg.warn("classes: print error", err=str(_e))
            finally:
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t0
                ) * 1000.0

        tracking_artifacts = pipeline_output.tracking
        shadow_trace_norm = pipeline_output.shadow_trace_norm

        if (
            tracker_shadow is not None
            and shadow_trace_norm is not None
            and tracking_artifacts.legacy_trace_norm is not None
        ):
            _dbg_timer_t0 = time.perf_counter()
            try:
                divergence_info = compare_decisions(
                    tracking_artifacts.legacy_trace_norm, shadow_trace_norm
                )
                if divergence_info:
                    shadow_divergence_count += 1
                    if shadow_logged < shadow_log_limit:
                        dbg.warn(
                            "identity.shadow.divergence",
                            frame=_frame_idx,
                            legacy_decision=divergence_info["legacy"],
                            shadow_decision=divergence_info["shadow"],
                            gap=divergence_info.get("gap"),
                        )
                        shadow_logged += 1
            finally:
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t0
                ) * 1000.0

        projectiles = list(pipeline_output.projectiles)

        if (
            dbg_verbose
            or dbg_force
            or (
                _frame_idx % max(1, dbg_every) == 0
                and os.environ.get("SF3_DEBUG_PROJECTILES", "0") == "1"
            )
        ):
            _dbg_timer_t0 = time.perf_counter()
            try:
                dbg.cat("projectiles").log(
                    {
                        "len": len(detection.proj_dets),
                        "tracks": len(projectiles),
                        "sample": detection.proj_dets[:3],
                    }
                )
            finally:
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t0
                ) * 1000.0

        state_bundle = pipeline_output.state_bundle
        state = state_bundle.state
        observation = state_bundle.observation

        if io is not None and not isinstance(io, InputAdapter):
            setattr(io, "game_state", state)
            setattr(io, "observation", observation)
        policy_ctx = runtime.policy_context()
        if policy_ctx is None:
            continue

        reset_input_timing = getattr(controller, "reset_input_timing", None)
        if callable(reset_input_timing):
            try:
                reset_input_timing()
            except Exception:
                pass
        actions_allowed, gating_reasons = runtime.actions_allowed()
        policy_time_ms = 0.0
        selected_action_name: Optional[str] = None
        if actions_allowed and policy_backend is not None:
            _dbg_timer_t0 = time.perf_counter()
            dbg.cat("policy").log(
                {
                    "frame": _frame_idx,
                    "bbox_p1": state.tracking.bbox_p1,
                    "bbox_p2": state.tracking.bbox_p2,
                }
            )
            telemetry_debug_time_ms += (time.perf_counter() - _dbg_timer_t0) * 1000.0
            _policy_t0 = time.perf_counter()
            try:
                intent = policy_backend.decide(policy_ctx)
                selected_action_name = getattr(intent, "name", None)
                _dbg_timer_t1 = time.perf_counter()
                dbg.cat("policy").debug(
                    {"intent": intent.name, "urgency": intent.urgency}
                )
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t1
                ) * 1000.0
                if selected_action_name:
                    runtime.record_action(selected_action_name)
            except Exception as e:
                _dbg_timer_t1 = time.perf_counter()
                dbg.error(
                    "policy.backend.error",
                    err=str(e),
                    frame=_frame_idx,
                    bbox_p1=state.tracking.bbox_p1,
                    bbox_p2=state.tracking.bbox_p2,
                )
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t1
                ) * 1000.0
            finally:
                policy_time_ms = (time.perf_counter() - _policy_t0) * 1000.0
        else:
            if gating_reasons:
                dbg.cat("policy").debug({"gate_block": list(gating_reasons)})
            runtime.play_idle()
            selected_action_name = "IDLE"
            actions_allowed = False

        input_time_ms = float(getattr(controller, "last_input_time_ms", 0.0))

        if metrics is not None and (_frame_idx % max(1, _dbg_rate) == 0):
            _dbg_timer_t0 = time.perf_counter()
            try:
                metrics.log_frame(state.telemetry)
                metrics.maybe_flush()
            except Exception:
                pass
            finally:
                telemetry_debug_time_ms += (
                    time.perf_counter() - _dbg_timer_t0
                ) * 1000.0

        if renderer is not None and cfg.debug:
            render_inputs = RenderInputs(
                hp_p1=hp_p1,
                hp_p2=hp_p2,
                hp_drop_p1=hp_drop_p1,
                hp_drop_p2=hp_drop_p2,
                meter_p1=meter_p1,
                meter_p2=meter_p2,
                mtr_gain_p1=mtr_gain_p1,
                mtr_gain_p2=mtr_gain_p2,
                stock_ge1_p1=stock_ge1_p1,
                stock_ge1_p2=stock_ge1_p2,
                roi_m1=roi_m1,
                roi_m2=roi_m2,
                dets=dets,
                projectiles=projectiles,
                detect_time_ms=float(getattr(detection, "detect_time_ms", 0.0)),
                hud_time_ms=hud_time_ms,
                observation_time_ms=observation_time_ms,
                policy_time_ms=policy_time_ms,
                input_time_ms=input_time_ms,
                telemetry_debug_time_ms=telemetry_debug_time_ms,
            )
            if render_debug_frame(
                renderer, cfg, vis, tracking_artifacts, render_inputs
            ):
                return
