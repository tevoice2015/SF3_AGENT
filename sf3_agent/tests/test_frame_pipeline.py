# tests/test_frame_pipeline.py
﻿import numpy as np
import pytest

from sf3_agent.runtime.frame_pipeline import HUDProcessor, build_game_state
from sf3_agent.runtime.main_loop import LoopConfig
from sf3_agent.runtime.game_state import (
    HUDSnapshot,
    TrackingSnapshot,
    DetectionSnapshot,
    ProjectileTrackSnapshot,
)


class StubStabilizer:
    def __init__(self) -> None:
        self.calls: list[tuple[float, tuple[int, int, int]]] = []

    def update(self, value: float, presence: tuple[int, int, int]) -> float:
        self.calls.append((value, presence))
        return value


def _make_loop_cfg() -> LoopConfig:
    return LoopConfig(
        roi_hp_p1=(0, 0, 4, 4),
        roi_hp_p2=(4, 0, 8, 4),
        roi_meter_p1=(0, 4, 4, 8),
        roi_meter_p2=(4, 4, 8, 8),
        roi_meter_digit_p1=(0, 8, 2, 10),
        roi_meter_digit_p2=(2, 8, 4, 10),
    )


def _make_vis(cfg: LoopConfig) -> np.ndarray:
    return np.zeros((cfg.base_h, cfg.base_w, 3), dtype=np.uint8)


def test_hud_processor_tracks_history():
    cfg = _make_loop_cfg()
    hp_iter = iter([100.0, 90.0, 80.0, 70.0])
    meter_iter = iter([
        (40.0, (10, 2, 5)),
        (35.0, (9, 2, 5)),
        (60.0, (14, 3, 5)),
        (55.0, (13, 3, 5)),
    ])
    stock_iter = iter([False, False, True, True])

    def fake_health(_roi):
        return next(hp_iter)

    def fake_meter(_roi, *, side: str, return_presence: bool):
        val, presence = next(meter_iter)
        if return_presence:
            return val, presence
        return val

    def fake_stock(_roi):
        return next(stock_iter)

    hud_compute = {
        "health": fake_health,
        "meter": fake_meter,
        "stock_ge1": fake_stock,
    }
    stab_p1 = StubStabilizer()
    stab_p2 = StubStabilizer()
    hud_processor = HUDProcessor(cfg, hud_compute, {"p1": stab_p1, "p2": stab_p2})

    vis = _make_vis(cfg)
    result1 = hud_processor.process(vis, now_t=0.0)
    snap1 = result1.hud_snapshot
    assert snap1.hp_p1 == 100.0
    assert snap1.meter_p1 == 40.0
    assert snap1.recent_hit_on_p1 is False
    assert result1.roi_hp_p1.shape[:2] == (4, 4)
    assert stab_p1.calls[0] == (40.0, (10, 2, 5))

    result2 = hud_processor.process(vis, now_t=0.5)
    snap2 = result2.hud_snapshot
    assert snap2.hp_p1 == 80.0
    assert snap2.hp_drop_p1 == pytest.approx(20.0)
    assert snap2.recent_hit_on_p1 is True
    assert snap2.meter_gain_p1 == pytest.approx(20.0)
    assert snap2.meter_p1 == pytest.approx(50.0)
    assert snap2.meter_presence_p1 == (14, 3, 5)


def test_build_game_state_populates_telemetry():
    cfg = _make_loop_cfg()
    hud_compute = {
        "health": lambda _roi: 100.0,
        "meter": lambda _roi, *, side, return_presence: (50.0, (10, 2, 5)),
        "stock_ge1": lambda _roi: True,
    }
    hud_processor = HUDProcessor(cfg, hud_compute, {"p1": StubStabilizer(), "p2": StubStabilizer()})
    vis = _make_vis(cfg)
    hud_result = hud_processor.process(vis, now_t=0.0)

    tracking = TrackingSnapshot(
        bbox_p1=(1, 2, 3, 4),
        bbox_p2=(5, 6, 7, 8),
        cxcywh_p1=(10.0, 11.0, 12.0, 13.0),
        cxcywh_p2=(14.0, 15.0, 16.0, 17.0),
        inited=True,
        ready=True,
        palette_locked=True,
        facing_right=True,
    )
    detection = DetectionSnapshot(
        fighters=("fighter",),
        projectile_tracks=(
            ProjectileTrackSnapshot(id=1, cx=1.0, cy=2.0, vx=0.5, vy=0.25),
        ),
        projectile_classes=frozenset({"projectile"}),
    )

    state = build_game_state(
        frame_index=5,
        timestamp=1.23,
        base_size=(cfg.base_w, cfg.base_h),
        cfg=cfg,
        hud_result=hud_result,
        tracking_snapshot=tracking,
        detection_snapshot=detection,
    )

    assert state.hud is hud_result.hud_snapshot
    assert state.tracking == tracking
    telemetry = state.telemetry
    assert telemetry["hp_p1"] == 100.0
    assert telemetry["projectiles"] == [{'id': 1, 'cx': 1.0, 'cy': 2.0, 'vx': 0.5, 'vy': 0.25}]