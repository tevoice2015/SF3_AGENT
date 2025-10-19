# policy/base.py
from abc import ABC, abstractmethod
from typing import Optional, Tuple

from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import PolicyInput

BBoxLike = Optional[Tuple[float, float, float, float]]  # (cx, cy, w, h) o None


class BasePolicy(ABC):
    """
    Interfaz común para todas las policies.
    step(me, opp, context) -> None
      - me:  (cx, cy, w, h) de mi bbox o None
      - opp: (cx, cy, w, h) del oponente o None
      - context: PolicyContext opcional con estado/telemetría
    """

    def __init__(self, io: PolicyInput, i_am_p1: bool = True):
        self.io = io
        self.i_am_p1 = bool(i_am_p1)

    @abstractmethod
    def step(
        self, me: BBoxLike, opp: BBoxLike, context: Optional[PolicyContext] = None
    ) -> None: ...
