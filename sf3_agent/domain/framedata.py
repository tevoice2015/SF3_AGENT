from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

Button = Literal[
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "LP",
    "MP",
    "HP",
    "LK",
    "MK",
    "HK",
    "START",
]


@dataclass(frozen=True, slots=True)
class Window:
    start: int  # inclusive
    end: int  # inclusive


@dataclass(frozen=True, slots=True)
class Move:
    name: str
    input_sequence: List[List[Button]]  # ticks -> simultaneous buttons
    startup: int
    active: int
    recovery: int
    cancel_into: Tuple[str, ...] = ()
    buffer_window: Optional[Window] = None
    kara_window: Optional[Window] = None
