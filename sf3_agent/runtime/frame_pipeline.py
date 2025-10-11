# runtime/frame_pipeline.py
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Optional, Tuple

import numpy as np

from sf3_agent.runtime.hud_utils import hp_drop_recent, mtr_gain_recent
from sf3_agent.runtime.game_state import HUDSnapshot, GameState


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
