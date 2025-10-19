from __future__ import annotations

import random
import time
from typing import Tuple, Optional

from sf3_agent.domain import ActionIntent
from sf3_agent.policy.actions import resolve_action_sequence, compute_facing_right
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import PolicyInput


class MLPolicy:
    """
    Placeholder para integraci��n futura (BC/RL/imitaci��n).
    Actualmente genera acciones aleatorias acotadas y expone el �ltimo ActionIntent.
    Sustituye 'step' por el forward() real de tu modelo cuando est� listo.
    """

    def __init__(self, io: PolicyInput, cooldown_ms: int = 120, i_am_p1: bool = True):
        self.io = io
        self.last_action_t = 0.0
        self.cooldown_ms = int(cooldown_ms)
        self.i_am_p1 = bool(i_am_p1)
        self.last_action_intent: Optional[ActionIntent] = None

    def _ready(self) -> bool:
        return (time.time() - self.last_action_t) * 1000.0 >= self.cooldown_ms

    def step(
        self,
        me_cxcywh: Tuple[float, float, float, float] | None,
        opp_cxcywh: Tuple[float, float, float, float] | None,
        context: PolicyContext | None = None,
    ) -> None:
        if not me_cxcywh or not opp_cxcywh or not self._ready():
            return
        facing_right = compute_facing_right(me_cxcywh[0], opp_cxcywh[0])
        candidates = ["QCF_LP", "QCF_MP", "WALK_FWD", "WALK_BACK", "CR_MK", "ST_MP"]
        action = random.choice(candidates)
        self.io.play_action(resolve_action_sequence(action, facing_right))
        self.last_action_t = time.time()
        self.last_action_intent = ActionIntent(name=action, urgency=0.5)
