# runtime/frame_pipeline.py
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from sf3_agent.runtime.hud_utils import hp_drop_recent, mtr_gain_recent
from sf3_agent.runtime.game_state import GameState, HUDSnapshot
from sf3_agent.state import (
    DetectionSnapshot,
    Det,
    IdentityRuntimeState,
    Observation,
    ProjectileTrackSnapshot,
    TrackingSnapshot,
)


@dataclass
class HUDProcessingResult:
    hud_snapshot: HUDSnapshot
    roi_hp_p1: np.ndarray
    roi_hp_p2: np.ndarray
    roi_meter_p1: np.ndarray
    roi_meter_p2: np.ndarray
    roi_digit_p1: np.ndarray
    roi_digit_p2: np.ndarray
    meter_presence_p1: Tuple[int, int, int]
    meter_presence_p2: Tuple[int, int, int]


class HUDProcessor:
    """Stateful helper that computes HUD snapshots and rolling metrics."""

    def __init__(
        self,
        cfg,
        hud_compute: Dict[str, Any],
        hud_stabilizers: Dict[str, Any],
    ) -> None:
        self.cfg = cfg
        self.hud_compute = hud_compute
        self.hud_stabilizers = hud_stabilizers
        self.hit_window = cfg.hit_window
        self.hit_thresh = cfg.hit_thresh

        self.hp_hist_p1: list[Tuple[float, float]] = []
        self.hp_hist_p2: list[Tuple[float, float]] = []
        self.mtr_hist_p1: deque[float] = deque(maxlen=5)
        self.mtr_hist_p2: deque[float] = deque(maxlen=5)
        self.mtr_hist_ts_p1: list[Tuple[float, float]] = []
        self.mtr_hist_ts_p2: list[Tuple[float, float]] = []

    def process(self, vis: np.ndarray, now_t: float) -> HUDProcessingResult:
        cfg = self.cfg

        # --- HP ---
        x1, y1, x2, y2 = cfg.roi_hp_p1
        roi_hp1 = vis[y1:y2, x1:x2].copy()
        x1, y1, x2, y2 = cfg.roi_hp_p2
        roi_hp2 = vis[y1:y2, x1:x2].copy()
        hp_p1 = float(self.hud_compute["health"](roi_hp1))
        hp_p2 = float(self.hud_compute["health"](roi_hp2))

        # --- Meter ---
        x1, y1, x2, y2 = cfg.roi_meter_p1
        roi_m1 = vis[y1:y2, x1:x2].copy()
        x1, y1, x2, y2 = cfg.roi_meter_p2
        roi_m2 = vis[y1:y2, x1:x2].copy()
        meter_p1_raw, pres1 = self.hud_compute["meter"](
            roi_m1, side="left", return_presence=True
        )
        meter_p2_raw, pres2 = self.hud_compute["meter"](
            roi_m2, side="right", return_presence=True
        )
        meter_p1 = float(self.hud_stabilizers["p1"].update(meter_p1_raw, pres1))
        meter_p2 = float(self.hud_stabilizers["p2"].update(meter_p2_raw, pres2))
        self.mtr_hist_p1.append(meter_p1)
        self.mtr_hist_p2.append(meter_p2)
        meter_p1 = float(np.median(self.mtr_hist_p1))
        meter_p2 = float(np.median(self.mtr_hist_p2))

        # --- Meter digits ---
        x1, y1, x2, y2 = cfg.roi_meter_digit_p1
        roi_d1 = vis[y1:y2, x1:x2]
        x1, y1, x2, y2 = cfg.roi_meter_digit_p2
        roi_d2 = vis[y1:y2, x1:x2]
        stock_ge1_p1 = bool(self.hud_compute["stock_ge1"](roi_d1))
        stock_ge1_p2 = bool(self.hud_compute["stock_ge1"](roi_d2))

        # --- Rolling histories ---
        self.hp_hist_p1.append((now_t, hp_p1))
        self.hp_hist_p2.append((now_t, hp_p2))
        if len(self.hp_hist_p1) > 120:
            self.hp_hist_p1.pop(0)
        if len(self.hp_hist_p2) > 120:
            self.hp_hist_p2.pop(0)

        self.mtr_hist_ts_p1.append((now_t, meter_p1))
        self.mtr_hist_ts_p2.append((now_t, meter_p2))
        if len(self.mtr_hist_ts_p1) > 120:
            self.mtr_hist_ts_p1.pop(0)
        if len(self.mtr_hist_ts_p2) > 120:
            self.mtr_hist_ts_p2.pop(0)

        hp_drop_p1 = hp_drop_recent(self.hp_hist_p1, self.hit_window)
        hp_drop_p2 = hp_drop_recent(self.hp_hist_p2, self.hit_window)
        mtr_gain_p1 = mtr_gain_recent(self.mtr_hist_ts_p1, self.hit_window)
        mtr_gain_p2 = mtr_gain_recent(self.mtr_hist_ts_p2, self.hit_window)
        recent_hit_on_p1 = hp_drop_p1 >= self.hit_thresh
        recent_hit_on_p2 = hp_drop_p2 >= self.hit_thresh

        hud_snapshot = HUDSnapshot(
            hp_p1=hp_p1,
            hp_p2=hp_p2,
            meter_p1=meter_p1,
            meter_p2=meter_p2,
            meter_raw_p1=float(meter_p1_raw),
            meter_raw_p2=float(meter_p2_raw),
            meter_presence_p1=tuple(int(x) for x in pres1),
            meter_presence_p2=tuple(int(x) for x in pres2),
            stock_ge1_p1=stock_ge1_p1,
            stock_ge1_p2=stock_ge1_p2,
            hp_drop_p1=hp_drop_p1,
            hp_drop_p2=hp_drop_p2,
            meter_gain_p1=mtr_gain_p1,
            meter_gain_p2=mtr_gain_p2,
            recent_hit_on_p1=recent_hit_on_p1,
            recent_hit_on_p2=recent_hit_on_p2,
        )

        return HUDProcessingResult(
            hud_snapshot=hud_snapshot,
            roi_hp_p1=roi_hp1,
            roi_hp_p2=roi_hp2,
            roi_meter_p1=roi_m1,
            roi_meter_p2=roi_m2,
            roi_digit_p1=roi_d1,
            roi_digit_p2=roi_d2,
            meter_presence_p1=tuple(int(x) for x in pres1),
            meter_presence_p2=tuple(int(x) for x in pres2),
        )


def build_game_state(
    *,
    frame_index: int,
    timestamp: float,
    base_size: Tuple[int, int],
    cfg,
    hud_result: HUDProcessingResult,
    tracking_snapshot,
    detection_snapshot,
    extras: Optional[Dict[str, Any]] = None,
) -> GameState:
    extras_proxy = MappingProxyType(dict(extras)) if extras else None
    return GameState(
        frame_index=frame_index,
        timestamp=timestamp,
        base_size=base_size,
        hud=hud_result.hud_snapshot,
        tracking=tracking_snapshot,
        detections=detection_snapshot,
        config=cfg,
        extras=extras_proxy,
    )


@dataclass(frozen=True)
class RuntimeStateBundle:
    state: GameState
    observation: Observation
    detection_snapshot: DetectionSnapshot
    identity_extras: Dict[str, Any]


def _to_cxcywh(
    bb: Optional[Tuple[int, int, int, int]],
) -> Optional[Tuple[float, float, float, float]]:
    if bb is None or len(bb) < 4:
        return None
    x, y, w, h = bb
    return (
        x + w / 2.0,
        y + h / 2.0,
        float(w),
        float(h),
    )


def build_state_bundle(
    *,
    frame_index: int,
    timestamp: float,
    base_size: Tuple[int, int],
    cfg,
    hud_result: HUDProcessingResult,
    detection_snapshot: DetectionSnapshot,
    domain_dets: Sequence[Det],
    tracking_snapshot: TrackingSnapshot,
    tracker_bbox_p1: Optional[Tuple[int, int, int, int]],
    tracker_bbox_p2: Optional[Tuple[int, int, int, int]],
    tracker_inited: bool,
    tracker_ready: bool,
    tracker_palette_locked: bool,
    identity_trace: Optional[Mapping[str, Any]],
    projectile_tracks: Sequence[Dict[str, Any]],
    proj_classes: Iterable[str],
    shadow_trace_norm: Optional[Dict[str, Any]] = None,
    shadow_divergence_count: int = 0,
) -> RuntimeStateBundle:
    hud_snapshot = hud_result.hud_snapshot
    projectile_snapshots = tuple(
        ProjectileTrackSnapshot.from_runtime(t) for t in (projectile_tracks or [])
    )

    identity_extras: Dict[str, Any] = {}
    if identity_trace:
        for key, value in {
            "id_decision": identity_trace.get("decision"),
            "id_gap_h0": identity_trace.get("gap_h0"),
            "id_swap_gap": identity_trace.get("swap_gap"),
            "id_score_h0": identity_trace.get("score_h0"),
            "id_score_h1": identity_trace.get("score_h1"),
            "id_uncertain_streak": identity_trace.get("uncertain_streak"),
            "id_freeze": identity_trace.get("freeze"),
            "id_switch_count": identity_trace.get("switch_count"),
            "id_cooldown_remaining": identity_trace.get("cooldown_remaining"),
            "id_time_since_last_switch": identity_trace.get("time_since_last_switch"),
            "id_pair_iou": identity_trace.get("pair_iou"),
            "id_anchors_ready": identity_trace.get("anchors_ready"),
            "id_confidence": identity_trace.get("identity_confidence"),
        }.items():
            if value is not None:
                identity_extras[key] = value
    if shadow_trace_norm is not None:
        identity_extras["shadow_trace"] = shadow_trace_norm
        identity_extras["shadow_divergences"] = shadow_divergence_count

    observation = Observation(
        frame_idx=frame_index,
        dets=tuple(domain_dets),
        tracking=tracking_snapshot,
        hud=hud_snapshot,
    )
    identity_extras["domain_observation"] = observation
    identity_extras["domain_tracking"] = tracking_snapshot

    identity_state = IdentityRuntimeState(
        bbox_p1=tracker_bbox_p1,
        bbox_p2=tracker_bbox_p2,
        cxcywh_p1=_to_cxcywh(tracker_bbox_p1),
        cxcywh_p2=_to_cxcywh(tracker_bbox_p2),
        inited=tracker_inited,
        ready=tracker_ready,
        palette_locked=tracker_palette_locked,
        facing_right=None,
        identity_decision=identity_trace.get("decision") if identity_trace else None,
        identity_confidence=(
            identity_trace.get("identity_confidence") if identity_trace else None
        ),
        identity_gap=identity_trace.get("gap_h0") if identity_trace else None,
        identity_uncertain_streak=(
            int(identity_trace.get("uncertain_streak"))
            if identity_trace and identity_trace.get("uncertain_streak") is not None
            else None
        ),
        identity_freeze=(
            bool(identity_trace.get("freeze"))
            if identity_trace and identity_trace.get("freeze") is not None
            else None
        ),
        identity_switch_count=(
            int(identity_trace.get("switch_count"))
            if identity_trace and identity_trace.get("switch_count") is not None
            else None
        ),
        identity_cooldown_remaining=(
            identity_trace.get("cooldown_remaining") if identity_trace else None
        ),
        identity_time_since_switch=(
            identity_trace.get("time_since_last_switch") if identity_trace else None
        ),
    )

    enriched_detection = DetectionSnapshot(
        fighters=detection_snapshot.fighters,
        all_objects=detection_snapshot.all_objects,
        projectile_candidates=detection_snapshot.projectile_candidates,
        projectile_tracks=projectile_snapshots,
        projectile_classes=frozenset({str(x).lower() for x in proj_classes}),
    )

    state = build_game_state(
        frame_index=frame_index,
        timestamp=timestamp,
        base_size=base_size,
        cfg=cfg,
        hud_result=hud_result,
        tracking_snapshot=identity_state,
        detection_snapshot=enriched_detection,
        extras=identity_extras if identity_extras else None,
    )

    return RuntimeStateBundle(
        state=state,
        observation=observation,
        detection_snapshot=enriched_detection,
        identity_extras=identity_extras,
    )
