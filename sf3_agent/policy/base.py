# policy/base.py
from abc import ABC, abstractmethod
from typing import Optional, Tuple

BBoxLike = Optional[Tuple[float, float, float, float]]  # (cx, cy, w, h) o None


class BasePolicy(ABC):
    """
    Interfaz común para todas las policies.
    step(me, opp, state) -> None
      - me:  (cx, cy, w, h) de mi bbox o None
      - opp: (cx, cy, w, h) del oponente o None
      - state: dict opcional (telemetría/hud/otros)
    """

    def __init__(self, io, i_am_p1: bool = True):
        self.io = io
        self.i_am_p1 = bool(i_am_p1)

    @abstractmethod
    def step(
        self, me: BBoxLike, opp: BBoxLike, state: Optional[dict] = None
    ) -> None: ...
