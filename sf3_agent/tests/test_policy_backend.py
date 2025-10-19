from types import SimpleNamespace

import pytest

from sf3_agent.domain import ActionIntent
from sf3_agent.domain import Observation
from sf3_agent.domain import Track
from sf3_agent.domain import TrackingSnapshot
from sf3_agent.state.snapshots import HUDSnapshot
from sf3_agent.policy.backend import ScriptedPolicyBackend
from sf3_agent.policy.base import BasePolicy
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import InputAdapter


def _dummy_hud() -> HUDSnapshot:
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


class DummyPolicy(BasePolicy):
    def __init__(self, *, i_am_p1: bool = True) -> None:
        super().__init__(InputAdapter(None), i_am_p1=i_am_p1)
        self.calls = []

    def step(self, me, opp, context: PolicyContext | None = None) -> None:  # type: ignore[override]
        self.calls.append((me, opp, context))
        self.last_action_intent = ActionIntent(name="dummy_action", urgency=0.7)


class NoIntentPolicy(BasePolicy):
    def __init__(self, *, i_am_p1: bool = True) -> None:
        super().__init__(InputAdapter(None), i_am_p1=i_am_p1)
        self.calls = []

    def step(self, me, opp, context: PolicyContext | None = None) -> None:  # type: ignore[override]
        self.calls.append((me, opp, context))
        # Intentionally do not set last_action_intent to trigger default fallback.


def test_scripted_backend_uses_observation_tracks():
    track_p1 = Track(track_id=1, cls="p1", xyxy=(10, 20, 30, 50), age=4, last_seen=1)
    track_p2 = Track(track_id=2, cls="p2", xyxy=(200, 30, 240, 70), age=2, last_seen=1)
    tracking = TrackingSnapshot(frame_idx=1, tracks=[track_p1, track_p2])
    observation = Observation(
        frame_idx=1,
        dets=(),
        tracking=tracking,
        hud=_dummy_hud(),
    )
    dummy_state = SimpleNamespace(
        tracking=SimpleNamespace(cxcywh_p1=None, cxcywh_p2=None)
    )
    context = PolicyContext(state=dummy_state, observation=observation)

    policy = DummyPolicy(i_am_p1=True)
    backend = ScriptedPolicyBackend(policy)
    intent = backend.decide(context)

    assert policy.calls, "Policy step should be invoked via backend."
    me, opp, passed_context = policy.calls[0]
    assert passed_context is context
    assert me == pytest.approx((20.0, 35.0, 20.0, 30.0))
    assert opp == pytest.approx((220.0, 50.0, 40.0, 40.0))
    assert intent is policy.last_action_intent
    assert intent.name == "dummy_action"
    assert intent.urgency == pytest.approx(0.7)


def test_scripted_backend_fallbacks_to_state_and_generates_default_intent():
    tracking_state = SimpleNamespace(
        cxcywh_p1=(10.0, 10.0, 20.0, 30.0),
        cxcywh_p2=(30.0, 10.0, 20.0, 30.0),
    )
    dummy_state = SimpleNamespace(tracking=tracking_state)
    context = PolicyContext(state=dummy_state, observation=None)

    policy = NoIntentPolicy(i_am_p1=False)
    backend = ScriptedPolicyBackend(policy)
    intent = backend.decide(context)

    assert policy.calls, "Policy step should be invoked via backend."
    me, opp, _ = policy.calls[0]
    # i_am_p1=False should swap the roles compared to stored state.
    assert me == tracking_state.cxcywh_p2
    assert opp == tracking_state.cxcywh_p1
    assert isinstance(intent, ActionIntent)
    assert intent.name == f"{policy.__class__.__name__}.step"
    assert intent.urgency == pytest.approx(1.0)
