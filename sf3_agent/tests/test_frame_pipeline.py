# tests/test_frame_pipeline.py
import numpy as np
import pytest

from sf3_agent.runtime.frame_pipeline import (
    HUDProcessor,
    HUDProcessingResult,
    build_game_state,
)
from sf3_agent.runtime.main_loop import LoopConfig
from sf3_agent.runtime.game_state import (
    HUDSnapshot,
    IdentityRuntimeState,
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

    hp_values = [100.0, 90.0, 80.0, 70.0]
    meter_values = [
        (40.0, (10, 2, 5)),
        (35.0, (9, 2, 5)),
        (60.0, (14, 3, 5)),
        (55.0, (13, 3, 5)),
    ]
    stock_values = [False, False, True, True]
    call_count = {"health": 0, "meter": 0, "stock": 0}

    def fake_health(_roi):
        idx = min(len(hp_values) - 1, call_count["health"] // 2)
        call_count["health"] += 1
        return hp_values[idx]

    def fake_meter(_roi, *, side: str, return_presence: bool):
        idx = min(len(meter_values) - 1, call_count["meter"] // 2)
        call_count["meter"] += 1
        val, presence = meter_values[idx]
        if return_presence:
            return val, presence
        return val

    def fake_stock(_roi):
        idx = min(len(stock_values) - 1, call_count["stock"] // 2)
        call_count["stock"] += 1
        return stock_values[idx]

    stab_p1 = StubStabilizer()
    stab_p2 = StubStabilizer()
    hud_compute = {
        "health": fake_health,
        "meter": fake_meter,
        "stock_ge1": fake_stock,
    }
    hud_stabilizers = {"p1": stab_p1, "p2": stab_p2}

    proc = HUDProcessor(cfg, hud_compute, hud_stabilizers)
    vis = _make_vis(cfg)

    timestamps = [0.0, 0.1, 0.2, 0.3]
    for ts in timestamps:
        result = proc.process(vis, ts)

    snapshot = result.hud_snapshot

    assert snapshot.hp_drop_p1 == pytest.approx(30.0)
    assert snapshot.hp_drop_p2 == pytest.approx(30.0)
    assert snapshot.meter_gain_p1 == pytest.approx(10.0)
    assert snapshot.meter_gain_p2 == pytest.approx(10.0)
    assert snapshot.recent_hit_on_p1 is True
    assert snapshot.recent_hit_on_p2 is True
    assert stab_p1.calls and stab_p2.calls


def _make_hud_result() -> HUDProcessingResult:
    hud = HUDSnapshot(
        hp_p1=100.0,
        hp_p2=90.0,
        meter_p1=50.0,
        meter_p2=40.0,
        meter_raw_p1=60.0,
        meter_raw_p2=45.0,
        meter_presence_p1=(10, 2, 5),
        meter_presence_p2=(9, 2, 5),
        stock_ge1_p1=True,
        stock_ge1_p2=False,
        hp_drop_p1=5.0,
        hp_drop_p2=4.0,
        meter_gain_p1=3.0,
        meter_gain_p2=2.0,
        recent_hit_on_p1=False,
        recent_hit_on_p2=True,
    )
    roi = np.zeros((2, 2, 3), dtype=np.uint8)
    return HUDProcessingResult(
        hud_snapshot=hud,
        roi_hp_p1=roi.copy(),
        roi_hp_p2=roi.copy(),
        roi_meter_p1=roi.copy(),
        roi_meter_p2=roi.copy(),
        roi_digit_p1=roi.copy(),
        roi_digit_p2=roi.copy(),
        meter_presence_p1=(10, 2, 5),
        meter_presence_p2=(9, 2, 5),
    )


def _make_snapshots() -> (
    tuple[HUDProcessingResult, IdentityRuntimeState, DetectionSnapshot]
):
    hud_result = _make_hud_result()
    tracking = IdentityRuntimeState(
        bbox_p1=None,
        bbox_p2=None,
        cxcywh_p1=None,
        cxcywh_p2=None,
        inited=True,
        ready=True,
        palette_locked=True,
        facing_right=True,
    )
    projectile = ProjectileTrackSnapshot(
        id=1,
        cx=5.0,
        cy=6.0,
        vx=0.0,
        vy=0.0,
        bb=(0, 0, 10, 10),
    )
    detections = DetectionSnapshot(
        projectile_tracks=(projectile,),
        projectile_candidates=((0, 0, 10, 10),),
    )
    return hud_result, tracking, detections


def test_build_game_state():
    cfg = _make_loop_cfg()
    hud_result, tracking, detections = _make_snapshots()

    state = build_game_state(
        frame_index=123,
        timestamp=1.5,
        base_size=(cfg.base_w, cfg.base_h),
        cfg=cfg,
        hud_result=hud_result,
        tracking_snapshot=tracking,
        detection_snapshot=detections,
    )

    assert state.frame_index == 123
    assert state.hud.hp_p1 == 100.0
    assert state.hud.recent_hit_on_p2 is True
    assert len(state.detections.projectile_tracks) == 1
    assert state.detections.projectile_tracks[0].id == 1
    assert state.detections.projectile_tracks[0].bb == (0, 0, 10, 10)
