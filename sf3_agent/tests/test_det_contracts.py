import pytest

from sf3_agent.domain import (
    ActionIntent,
    CommandPlan,
    Det,
    GameStateSnapshot,
    HUDSnapshot,
    Observation,
    Track,
    TrackingSnapshot,
)


def _make_hud(
    *,
    p1_life: float,
    p2_life: float,
    p1_meter: float = 0.0,
    p2_meter: float = 0.0,
    p1_stocks: int = 0,
    p2_stocks: int = 0,
) -> HUDSnapshot:
    return HUDSnapshot(
        hp_p1=float(p1_life),
        hp_p2=float(p2_life),
        meter_p1=float(p1_meter),
        meter_p2=float(p2_meter),
        meter_raw_p1=float(p1_meter),
        meter_raw_p2=float(p2_meter),
        meter_presence_p1=(0, 0, 0),
        meter_presence_p2=(0, 0, 0),
        stock_ge1_p1=bool(p1_stocks),
        stock_ge1_p2=bool(p2_stocks),
        hp_drop_p1=0.0,
        hp_drop_p2=0.0,
        meter_gain_p1=0.0,
        meter_gain_p2=0.0,
        recent_hit_on_p1=False,
        recent_hit_on_p2=False,
    )


def test_det_and_tracking_snapshot_round_trip():
    det = Det(id=1, cls="fighter", xyxy=(10, 20, 30, 40), conf=0.95)
    track = Track(track_id=7, cls="p1", xyxy=(10, 20, 30, 40), age=3, last_seen=5)
    snapshot = TrackingSnapshot(frame_idx=12, tracks=[track])
    assert snapshot.frame_idx == 12
    assert tuple(snapshot.tracks) == (track,)
    assert snapshot.lost_ids is None
    assert det.xyxy == track.xyxy


def test_observation_bundle_uses_domain_objects():
    det = Det(id=None, cls="projectile", xyxy=(5, 5, 15, 15), conf=0.6)
    tracking = TrackingSnapshot(
        frame_idx=99,
        tracks=[
            Track(track_id=1, cls="p1", xyxy=(1, 1, 10, 10), age=4, last_seen=99),
            Track(track_id=2, cls="p2", xyxy=(20, 1, 30, 10), age=2, last_seen=99),
        ],
        new_ids=[1, 2],
    )
    hud = _make_hud(
        p1_life=100, p2_life=80, p1_meter=1.5, p2_meter=1.0, p1_stocks=3, p2_stocks=2
    )
    obs = Observation(frame_idx=99, dets=[det], tracking=tracking, hud=hud)
    assert obs.frame_idx == 99
    assert obs.dets[0].cls == "projectile"
    assert tuple(obs.tracking.new_ids or ()) == (1, 2)
    assert obs.hud.p1_life == 100


def test_game_state_snapshot_and_actions():
    hud = _make_hud(
        p1_life=50, p2_life=45, p1_meter=2.0, p2_meter=1.0, p1_stocks=1, p2_stocks=0
    )
    game_state = GameStateSnapshot(frame_idx=10, hud=hud, momentum=0.25)
    assert game_state.momentum == pytest.approx(0.25)
    assert game_state.hud.p2_life == 45

    intent = ActionIntent(name="dash", urgency=0.8)
    plan = CommandPlan(sequence=[["RIGHT", "RIGHT"], ["LP"]], hold_ms=30)
    assert intent.name == "dash"
    assert 0.0 <= intent.urgency <= 1.0
    assert plan.sequence[0] == ["RIGHT", "RIGHT"]
    assert plan.hold_ms == 30
