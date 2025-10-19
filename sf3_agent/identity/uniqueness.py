"""Color-based uniqueness evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from typing import Dict, Iterable, Sequence, Tuple

from .signature import ColorSignature


@dataclass(slots=True)
class ColorDeltaWeights:
    """Weights applied when comparing fighter color signatures."""

    hist: float = 1.0
    sv: float = 0.2
    bgr: float = 0.1
    part_names: Tuple[str, ...] = ("torso", "pants", "fine")
    part_weights: Tuple[float, ...] = (0.5, 0.3, 0.2)

    def normalized_part_weights(self, available: Iterable[str]) -> Dict[str, float]:
        available = list(available)
        base = dict(zip(self.part_names, self.part_weights))
        total = sum(base.get(part, 0.0) for part in available)
        if total <= 0.0:
            return {part: 0.0 for part in available}
        return {part: base.get(part, 0.0) / total for part in available}


def _l1_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(abs(float(x) - float(y)) for x, y in zip_longest(a, b, fillvalue=0.0))


def color_delta(
    signature_a: ColorSignature,
    signature_b: ColorSignature,
    weights: ColorDeltaWeights | None = None,
) -> float:
    """Return a weighted L1 distance between two color signatures."""
    weights = weights or ColorDeltaWeights()
    parts = set(signature_a.parts.keys()) & set(signature_b.parts.keys())
    if not parts:
        return float("inf")

    part_weight = weights.normalized_part_weights(parts)

    total = 0.0
    for part in parts:
        left = signature_a.parts[part]
        right = signature_b.parts[part]
        hist_delta = _l1_distance(left.hist_h, right.hist_h)
        sv_delta = _l1_distance(left.sv_median, right.sv_median)
        bgr_delta = _l1_distance(left.bgr_median, right.bgr_median)
        part_delta = (
            weights.hist * hist_delta + weights.sv * sv_delta + weights.bgr * bgr_delta
        )
        total += part_weight.get(part, 0.0) * part_delta
    return total


class StrictBandsController:
    """Tracks whether palette bands are too similar."""

    def __init__(self, u_delta: float) -> None:
        self.u_delta = float(max(0.0, u_delta))
        self.strict_mode: bool = False
        self.last_delta: float | None = None

    def reset(self) -> None:
        self.strict_mode = False
        self.last_delta = None

    def update(self, delta: float) -> bool:
        """Update internal strictness state and return the flag."""
        self.last_delta = float(delta)
        self.strict_mode = self.last_delta < self.u_delta
        return self.strict_mode
