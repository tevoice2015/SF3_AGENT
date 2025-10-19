from __future__ import annotations

from sf3_agent.policy.backend import ScriptedPolicyBackend
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent.domain import ActionIntent
from sf3_agent.state import (
    Observation,
    HUDSnapshot,
    IdentityRuntimeState,
    DetectionSnapshot,
    TrackingSnapshot,
    Track,
    GameState,
)


def _make_hud() -> HUDSnapshot:
    return HUDSnapshot(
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


def _make_tracking_state() -> IdentityRuntimeState:
    return IdentityRuntimeState(
        bbox_p1=(0, 0, 10, 10),
        bbox_p2=(20, 0, 30, 10),
        cxcywh_p1=(5.0, 5.0, 10.0, 10.0),
        cxcywh_p2=(25.0, 5.0, 10.0, 10.0),
        inited=True,
        ready=True,
        palette_locked=True,
    )


def _make_observation(hud: HUDSnapshot) -> Observation:
    track_p1 = Track(track_id=1, cls="p1", xyxy=(0, 0, 10, 10), age=0, last_seen=0)
    track_p2 = Track(track_id=2, cls="p2", xyxy=(20, 0, 30, 10), age=0, last_seen=0)
    tracking_snapshot = TrackingSnapshot(frame_idx=0, tracks=(track_p1, track_p2))
    return Observation(frame_idx=0, dets=tuple(), tracking=tracking_snapshot, hud=hud)


def _make_state(hud: HUDSnapshot) -> GameState:
    tracking_state = _make_tracking_state()
    detections = DetectionSnapshot()
    return GameState(
        frame_index=0,
        timestamp=0.0,
        base_size=(384, 224),
        hud=hud,
        tracking=tracking_state,
        detections=detections,
    )


def _make_context() -> PolicyContext:
    hud = _make_hud()
    state = _make_state(hud)
    observation = _make_observation(hud)
    return PolicyContext(state=state, observation=observation)


class DummyPolicy:
    def __init__(self):
        self.io = InputAdapter(None)
        self.i_am_p1 = True
        self.last_action_intent: ActionIntent | None = None

    def step(self, me, opp, context=None):
        self.last_action_intent = ActionIntent(name="dummy_step", urgency=0.5)


class NoIntentPolicy:
    def __init__(self):
        self.io = InputAdapter(None)
        self.i_am_p1 = True

    def step(self, me, opp, context=None):
        # No intent set -> backend should fabricate a safe default
        return None


def test_policy_backend_respects_policy_intent():
    backend = ScriptedPolicyBackend(DummyPolicy())
    context = _make_context()

    intent = backend.decide(context)

    assert isinstance(intent, ActionIntent)
    assert intent.name == "dummy_step"
    assert intent.urgency == 0.5


def test_policy_backend_falls_back_to_default_intent():
    backend = ScriptedPolicyBackend(NoIntentPolicy())
    context = _make_context()

    intent = backend.decide(context)

    assert isinstance(intent, ActionIntent)
    assert intent.name == "NoIntentPolicy.step"
