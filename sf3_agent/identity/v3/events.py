from __future__ import annotations
from .types import BBox


def crossup_likely(prevA: BBox, prevB: BBox, curA: BBox, curB: BBox) -> bool:
    prev_left = prevA.cx() < prevB.cx()
    cur_left = curA.cx() < curB.cx()
    return prev_left != cur_left


def apply_black_gate(round_black_active: bool) -> bool:
    return bool(round_black_active)
