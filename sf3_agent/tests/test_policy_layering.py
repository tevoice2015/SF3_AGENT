from pathlib import Path

from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.simple_fighter import SimpleFighterPolicy
from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent.state.snapshots import (
    GameState,
    HUDSnapshot,
    IdentityRuntimeState,
    DetectionSnapshot,
    TrackingSnapshot,
    Observation,
)


def _make_game_state() -> tuple[GameState, Observation]:
    hud = HUDSnapshot(
        hp_p1=100.0,
        hp_p2=100.0,
        meter_p1=0.0,
        meter_p2=0.0,
        meter_raw_p1=0.0,
        meter_raw_p2=0.0,
        meter_presence_p1=(0, 0, 0),
        meter_presence_p2=(0, 0, 0),
        stock_ge1_p1=False,
        stock_ge1_p2=False,
        hp_drop_p1=0.0,
        hp_drop_p2=0.0,
        meter_gain_p1=0.0,
        meter_gain_p2=0.0,
        recent_hit_on_p1=False,
        recent_hit_on_p2=False,
    )
    tracking_state = IdentityRuntimeState(
        bbox_p1=None,
        bbox_p2=None,
        cxcywh_p1=None,
        cxcywh_p2=None,
        inited=True,
        ready=True,
        palette_locked=True,
    )
    detection = DetectionSnapshot()
    game_state = GameState(
        frame_index=1,
        timestamp=0.0,
        base_size=(384, 224),
        hud=hud,
        tracking=tracking_state,
        detections=detection,
    )
    tracking_snapshot = TrackingSnapshot(frame_idx=1, tracks=tuple())
    observation = Observation(
        frame_idx=1,
        dets=tuple(),
        tracking=tracking_snapshot,
        hud=hud,
    )
    return game_state, observation


def test_policy_context_accepts_domain_gamestate():
    game_state, observation = _make_game_state()
    ctx = PolicyContext(state=game_state, observation=observation)
    assert ctx.state is game_state
    assert ctx.observation is observation


def test_simple_fighter_runs_with_domain_context():
    game_state, observation = _make_game_state()
    ctx = PolicyContext(state=game_state, observation=observation)
    policy = SimpleFighterPolicy(InputAdapter(None))
    policy.step((10.0, 10.0, 50.0, 50.0), (100.0, 10.0, 50.0, 50.0), ctx)


def test_policy_modules_do_not_import_runtime():
    policy_dir = Path("policy")
    offenders = []
    for path in policy_dir.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "sf3_agent.runtime" in text:
            offenders.append(str(path))
    assert not offenders, f"Runtime imports found in policy modules: {offenders}"
