from dataclasses import dataclass
from typing import List, Literal

Button = Literal[
    "UP", "DOWN", "LEFT", "RIGHT", "LP", "MP", "HP", "LK", "MK", "HK", "START"
]


@dataclass(frozen=True, slots=True)
class ActionIntent:
    """Semantic intent (what to do)."""

    name: str
    urgency: float  # 0..1


@dataclass(frozen=True, slots=True)
class CommandPlan:
    """Concrete input plan (how to do it)."""

    sequence: List[List[Button]]  # ticks → simultaneous buttons
    hold_ms: int = 0
