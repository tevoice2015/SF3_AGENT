"""Color signature construction utilities."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


PartStats = Mapping[str, Any]


@dataclass(slots=True)
class SignaturePart:
    """Aggregated statistics for a specific body part."""

    sv_median: Tuple[float, float]
    bgr_median: Tuple[float, float, float]
    hist_h: Tuple[float, ...]
    dominant_h_bin: int


@dataclass(slots=True)
class PlayerSignature:
    """Per-detection signature containing individual body parts."""

    torso: Optional[SignaturePart]
    pants: Optional[SignaturePart]
    fine: Optional[SignaturePart]


@dataclass(slots=True)
class ColorSignature:
    """Multi-band signature describing key fighter regions."""

    parts: Dict[str, SignaturePart]


def _median_vector(values: Iterable[Sequence[float]]) -> Tuple[float, ...]:
    vectors = list(values)
    if not vectors:
        return tuple()
    length = len(vectors[0])
    medians = []
    for idx in range(length):
        medians.append(
            float(
                statistics.median(float(vec[idx]) for vec in vectors if len(vec) > idx)
            )
        )
    return tuple(medians)


def _sum_hist(values: Iterable[Sequence[float]]) -> Tuple[float, ...]:
    total = [
        sum(float(v) for v in column) for column in zip_longest(*values, fillvalue=0.0)
    ]
    return tuple(total)


def _normalize_hist(hist: Sequence[float]) -> Tuple[float, ...]:
    total = sum(hist)
    if total <= 0.0:
        return tuple(float(0.0) for _ in hist)
    return tuple(float(v) / total for v in hist)


def _dominant_bin(hist: Sequence[float]) -> int:
    if not hist:
        return -1
    max_idx = 0
    max_val = hist[0]
    for idx, val in enumerate(hist):
        if val > max_val:
            max_val = val
            max_idx = idx
    return max_idx


def build_signature(
    samples: Sequence[PartStats],
    part_names: Sequence[str] | None = None,
) -> ColorSignature:
    """Aggregate frame part statistics into a single signature."""
    if part_names is None:
        part_names = ("torso", "pants", "fine")

    aggregated: Dict[str, Dict[str, list[Sequence[float]]]] = {}

    for sample in samples:
        if not isinstance(sample, Mapping):
            continue
        for part in part_names:
            part_stats = sample.get(part)
            if not isinstance(part_stats, Mapping):
                continue
            sv_mean = part_stats.get("sv_mean")
            bgr_mean = part_stats.get("bgr_mean")
            hist_h = part_stats.get("hist_h")
            if not (
                isinstance(sv_mean, (list, tuple))
                and isinstance(bgr_mean, (list, tuple))
                and isinstance(hist_h, (list, tuple))
            ):
                continue
            bucket = aggregated.setdefault(part, {"sv": [], "bgr": [], "hist": []})
            bucket["sv"].append(tuple(float(v) for v in sv_mean))
            bucket["bgr"].append(tuple(float(v) for v in bgr_mean))
            bucket["hist"].append(tuple(float(v) for v in hist_h))

    parts: Dict[str, SignaturePart] = {}

    for part, metrics in aggregated.items():
        sv = metrics["sv"]
        bgr = metrics["bgr"]
        hist = metrics["hist"]
        if not sv or not bgr or not hist:
            continue
        sv_median = _median_vector(sv)
        if len(sv_median) != 2:
            continue
        bgr_median = _median_vector(bgr)
        if len(bgr_median) != 3:
            continue
        hist_sum = _sum_hist(hist)
        hist_norm = _normalize_hist(hist_sum)
        parts[part] = SignaturePart(
            sv_median=(sv_median[0], sv_median[1]),
            bgr_median=(bgr_median[0], bgr_median[1], bgr_median[2]),
            hist_h=hist_norm,
            dominant_h_bin=_dominant_bin(hist_norm),
        )

    return ColorSignature(parts=parts)
