# policy/ml_policy.py
from __future__ import annotations
import random
import time
from typing import Tuple
from sf3_agent.runtime.input_io import InputIO
from sf3_agent.policy.actions import resolve_action_sequence, compute_facing_right


class MLPolicy:
    """
    Placeholder para integración futura (BC/RL/imitación).
    Por ahora, ejecuta una política aleatoria acotada como “dummy”.
    Reemplaza 'step' por el forward() de tu modelo cuando esté listo.
    """

    def __init__(self, io: InputIO, cooldown_ms: int = 120):
        self.io = io
        self.last_action_t = 0.0
        self.cooldown_ms = int(cooldown_ms)

    def _ready(self) -> bool:
        return (time.time() - self.last_action_t) * 1000.0 >= self.cooldown_ms

    def step(
        self,
        me_cxcywh: Tuple[float, float, float, float] | None,
        opp_cxcywh: Tuple[float, float, float, float] | None,
    ) -> None:
        if not me_cxcywh or not opp_cxcywh or not self._ready():
            return
        facing_right = compute_facing_right(me_cxcywh[0], opp_cxcywh[0])
        # “Menú” de acciones discretas provisional
        candidates = ["QCF_LP", "QCF_MP", "WALK_FWD", "WALK_BACK", "CR_MK", "ST_MP"]
        act = random.choice(candidates)
        self.io.play_action(resolve_action_sequence(act, facing_right))
        self.last_action_t = time.time()
