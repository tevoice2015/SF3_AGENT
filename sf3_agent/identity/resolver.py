"""Identity resolver that assigns detections to players using color/shape cues."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from .config import IdentityConfig
from .features import FeatureProvider
from .signature import ColorSignature, PlayerSignature, SignaturePart
from .uniqueness import ColorDeltaWeights, color_delta

BBox = Tuple[float, float, float, float]
DetectionPair = Tuple[Any, Any]


def _count_missing(sig: Optional[PlayerSignature]) -> int:
    if sig is None:
        return 3
    missing = 0
    if sig.torso is None:
        missing += 1
    if sig.pants is None:
        missing += 1
    if sig.fine is None:
        missing += 1
    return missing


def _player_to_color_signature(
    sig: Optional[PlayerSignature],
) -> Optional[ColorSignature]:
    if sig is None:
        return None
    parts: Dict[str, SignaturePart] = {}
    if sig.torso is not None:
        parts["torso"] = sig.torso
    if sig.pants is not None:
        parts["pants"] = sig.pants
    if sig.fine is not None:
        parts["fine"] = sig.fine
    if not parts:
        return None
    return ColorSignature(parts=parts)


def _extract_bbox(det: Any) -> Optional[BBox]:
    if det is None:
        return None
    if hasattr(det, "bbox"):
        value = getattr(det, "bbox")
    elif hasattr(det, "bb"):
        value = getattr(det, "bb")
    elif isinstance(det, dict):
        value = det.get("bbox") or det.get("bb")
    else:
        value = None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            return tuple(float(v) for v in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def _shape_cost(prev: BBox, current: BBox, diag: float) -> float:
    if diag <= 0.0:
        return 0.0
    px, py = prev[0], prev[1]
    cx, cy = current[0], current[1]
    return math.hypot(px - cx, py - cy) / diag


@dataclass(slots=True)
class IdentityResolver:
    """Assign detections to players given anchor signatures."""

    cfg: IdentityConfig
    provider: FeatureProvider
    _last_p1: Optional[BBox] = None
    _last_p2: Optional[BBox] = None
    _delta_weights: ColorDeltaWeights = field(init=False)

    def __post_init__(self) -> None:
        self._delta_weights = ColorDeltaWeights(
            part_weights=self.cfg.color_part_weights
        )

    def reset_round(self) -> None:
        self._last_p1 = None
        self._last_p2 = None

    def resolve(
        self,
        det_left: Any,
        det_right: Any,
        sig_p1: ColorSignature,
        sig_p2: ColorSignature,
        strict_mode: bool,
        frame_width: float,
        frame_height: float,
        cooldown_left: int,
    ) -> Tuple[Any, Any, Dict[str, float]]:
        diag = float(math.hypot(frame_width, frame_height))

        left_sig = self.provider.parts_signature_for(det_left)
        right_sig = self.provider.parts_signature_for(det_right)

        left_color = _player_to_color_signature(left_sig)
        right_color = _player_to_color_signature(right_sig)

        def hypothesis(assign_left_to_p1: bool) -> Tuple[float, Dict[str, float]]:
            if assign_left_to_p1:
                p1_sig_player = left_sig
                p2_sig_player = right_sig
                p1_color = left_color
                p2_color = right_color
                p1_bbox_candidate = _extract_bbox(det_left)
                p2_bbox_candidate = _extract_bbox(det_right)
            else:
                p1_sig_player = right_sig
                p2_sig_player = left_sig
                p1_color = right_color
                p2_color = left_color
                p1_bbox_candidate = _extract_bbox(det_right)
                p2_bbox_candidate = _extract_bbox(det_left)

            missing = _count_missing(p1_sig_player) + _count_missing(p2_sig_player)
            if strict_mode and self.cfg.strict_policy == "infinite" and missing > 0:
                return math.inf, {
                    "d": math.inf,
                    "s": 0.0,
                    "missing": float(missing),
                    "mpen": math.inf,
                }

            def _color_cost(
                anchor: ColorSignature, detected: Optional[ColorSignature]
            ) -> float:
                if detected is None:
                    return math.inf
                return color_delta(anchor, detected, self._delta_weights)

            color_cost = _color_cost(sig_p1, p1_color) + _color_cost(sig_p2, p2_color)

            shape_cost = 0.0
            if self._last_p1 is not None and p1_bbox_candidate is not None:
                shape_cost += _shape_cost(self._last_p1, p1_bbox_candidate, diag)
            if self._last_p2 is not None and p2_bbox_candidate is not None:
                shape_cost += _shape_cost(self._last_p2, p2_bbox_candidate, diag)

            penalty = 0.0
            if strict_mode and self.cfg.strict_policy == "penalty":
                penalty = self.cfg.missing_part_penalty * float(missing)

            mix = (
                self.cfg.id_w_color * color_cost
                + self.cfg.id_w_shape * shape_cost
                + penalty
            )

            return mix, {
                "d": float(color_cost),
                "s": float(shape_cost),
                "missing": float(missing),
                "mpen": float(penalty),
            }

        mix_h1, dbg_h1 = hypothesis(True)
        mix_h2, dbg_h2 = hypothesis(False)

        prefer_h1 = mix_h1 <= mix_h2 - self.cfg.side_bias
        prefer_h2 = mix_h2 < mix_h1 - self.cfg.side_bias
        if not (prefer_h1 or prefer_h2):
            prefer_h1 = True

        if prefer_h1:
            chosen_p1, chosen_p2 = det_left, det_right
            chosen_bbox_p1 = _extract_bbox(det_left)
            chosen_bbox_p2 = _extract_bbox(det_right)
        else:
            chosen_p1, chosen_p2 = det_right, det_left
            chosen_bbox_p1 = _extract_bbox(det_right)
            chosen_bbox_p2 = _extract_bbox(det_left)

        if chosen_bbox_p1 is not None:
            self._last_p1 = chosen_bbox_p1
        if chosen_bbox_p2 is not None:
            self._last_p2 = chosen_bbox_p2

        debug = {
            "mix_h1": float(mix_h1),
            "mix_h2": float(mix_h2),
            "d_h1": dbg_h1["d"],
            "d_h2": dbg_h2["d"],
            "s_h1": dbg_h1["s"],
            "s_h2": dbg_h2["s"],
            "missing_h1": dbg_h1["missing"],
            "missing_h2": dbg_h2["missing"],
            "penalty_h1": dbg_h1["mpen"],
            "penalty_h2": dbg_h2["mpen"],
            "strict_mode": strict_mode,
            "cooldown_left": float(cooldown_left),
        }
        debug["decision"] = "h1" if prefer_h1 else "h2"

        return chosen_p1, chosen_p2, debug
