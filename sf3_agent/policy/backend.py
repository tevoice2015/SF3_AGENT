from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Tuple

from sf3_agent.domain import ActionIntent
from sf3_agent.policy.context import PolicyContext
from sf3_agent.ports.policy import PolicyBackend
from sf3_agent.policy.io_adapter import InputAdapter, PolicyInput

if TYPE_CHECKING:
    from sf3_agent.policy.base import BasePolicy
    from sf3_agent.policy.ml_policy import MLPolicy  # pragma: no cover


@dataclass
class ScriptedPolicyBackend(PolicyBackend):
    policy: "BasePolicy"
    controller: InputAdapter | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        controller = getattr(self.policy, "io", None)
        if isinstance(controller, InputAdapter):
            self.controller = controller

    def reset(self) -> None:
        reset_fn = getattr(self.policy, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def attach_io(self, io: PolicyInput | InputAdapter | None) -> None:
        if io is None:
            return
        adapter: InputAdapter
        if isinstance(io, InputAdapter):
            adapter = io
        else:
            adapter = InputAdapter(io)
        self.controller = adapter
        setattr(self.policy, "io", adapter)

    def get_controller(self) -> InputAdapter | None:
        return self.controller

    def decide(self, context: PolicyContext) -> ActionIntent:
        def _xyxy_to_cxcywh(
            xyxy: Tuple[int, int, int, int] | None,
        ) -> Optional[Tuple[float, float, float, float]]:
            if not xyxy or len(xyxy) < 4:
                return None
            x1, y1, x2, y2 = xyxy
            w = float(x2 - x1)
            h = float(y2 - y1)
            if w <= 0.0 or h <= 0.0:
                return None
            cx = float(x1) + w / 2.0
            cy = float(y1) + h / 2.0
            return (cx, cy, w, h)

        def _from_observation() -> Tuple[
            Optional[Tuple[float, float, float, float]],
            Optional[Tuple[float, float, float, float]],
        ]:
            observation = context.observation
            if observation is None or observation.tracking is None:
                return (None, None)
            my_track = None
            opp_track = None
            for track in observation.tracking.tracks:
                label = (track.cls or "").lower()
                if label == "p1":
                    if getattr(self.policy, "i_am_p1", True):
                        my_track = track
                    else:
                        opp_track = track
                elif label == "p2":
                    if getattr(self.policy, "i_am_p1", True):
                        opp_track = track
                    else:
                        my_track = track
            me_bb = _xyxy_to_cxcywh(getattr(my_track, "xyxy", None))
            opp_bb = _xyxy_to_cxcywh(getattr(opp_track, "xyxy", None))
            return (me_bb, opp_bb)

        def _from_state() -> Tuple[
            Optional[Tuple[float, float, float, float]],
            Optional[Tuple[float, float, float, float]],
        ]:
            state = getattr(context, "state", None)
            tracking = getattr(state, "tracking", None)
            if tracking is None:
                return (None, None)
            if getattr(self.policy, "i_am_p1", True):
                return (
                    getattr(tracking, "cxcywh_p1", None),
                    getattr(tracking, "cxcywh_p2", None),
                )
            return (
                getattr(tracking, "cxcywh_p2", None),
                getattr(tracking, "cxcywh_p1", None),
            )

        me, opp = _from_observation()
        if me is None and opp is None:
            me, opp = _from_state()

        try:
            self.policy.step(me, opp, context)
        except TypeError:
            try:
                self.policy.step(me, opp)
            except Exception as exc:
                raise RuntimeError("Policy step failed") from exc

        intent = getattr(self.policy, "last_action_intent", None)
        if isinstance(intent, ActionIntent):
            return intent
        urgency = 1.0 if me is not None and opp is not None else 0.0
        intent = ActionIntent(
            name=f"{self.policy.__class__.__name__}.step",
            urgency=urgency,
        )
        setattr(self.policy, "last_action_intent", intent)
        return intent


@dataclass
class MLPolicyBackend(ScriptedPolicyBackend):
    policy: "MLPolicy"

    def decide(self, context: PolicyContext) -> ActionIntent:
        intent = super().decide(context)
        if intent.name == f"{self.policy.__class__.__name__}.step":
            intent = ActionIntent(name="ml_policy_step", urgency=intent.urgency)
            setattr(self.policy, "last_action_intent", intent)
        return intent
