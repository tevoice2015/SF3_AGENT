"""Configuration helpers for identity services."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple


def _get_env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(slots=True)
class IdentityConfig:
    """Runtime tuning knobs for identity sampling and evaluation."""

    anchor_min_samples: int = 6
    anchor_max_samples: int = 12
    anchor_min_conf: float = 0.55
    anchor_max_iou: float = 0.12
    jump_thresh: float = 0.05
    u_delta: float = 0.22
    color_part_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    id_w_color: float = 0.7
    id_w_shape: float = 0.3
    id_cooldown_frames: int = 6
    missing_part_penalty: float = 0.15
    strict_policy: str = "infinite"
    side_bias: float = 0.05

    def __post_init__(self) -> None:
        if self.anchor_min_samples < 1:
            self.anchor_min_samples = 1
        if self.anchor_max_samples < self.anchor_min_samples:
            self.anchor_max_samples = self.anchor_min_samples
        self.anchor_min_conf = max(0.0, min(1.0, self.anchor_min_conf))
        self.anchor_max_iou = max(0.0, min(1.0, self.anchor_max_iou))
        self.jump_thresh = max(0.0, self.jump_thresh)
        self.u_delta = max(0.0, self.u_delta)
        self.id_cooldown_frames = max(0, int(self.id_cooldown_frames))
        if self.strict_policy not in {"infinite", "penalty"}:
            self.strict_policy = "infinite"

    @classmethod
    def from_env(cls) -> "IdentityConfig":
        """Build configuration using process environment variables."""
        base = cls()
        return cls(
            anchor_min_samples=_get_env_int(
                "SF3_ID_ANCHOR_MIN", base.anchor_min_samples
            ),
            anchor_max_samples=_get_env_int(
                "SF3_ID_ANCHOR_MAX", base.anchor_max_samples
            ),
            anchor_min_conf=_get_env_float(
                "SF3_ID_ANCHOR_MIN_CONF", base.anchor_min_conf
            ),
            anchor_max_iou=_get_env_float("SF3_ID_ANCHOR_MAX_IOU", base.anchor_max_iou),
            jump_thresh=_get_env_float("SF3_ID_JUMP_THRESH", base.jump_thresh),
            u_delta=_get_env_float("SF3_ID_U_DELTA", base.u_delta),
            color_part_weights=base.color_part_weights,
            id_w_color=_get_env_float("SF3_ID_W_COLOR", base.id_w_color),
            id_w_shape=_get_env_float("SF3_ID_W_SHAPE", base.id_w_shape),
            id_cooldown_frames=_get_env_int(
                "SF3_ID_COOLDOWN_FRAMES", base.id_cooldown_frames
            ),
            missing_part_penalty=_get_env_float(
                "SF3_ID_MISSING_PART_PENALTY", base.missing_part_penalty
            ),
            strict_policy=os.getenv("SF3_ID_STRICT_POLICY", base.strict_policy),
            side_bias=_get_env_float("SF3_ID_SIDE_BIAS", base.side_bias),
        )
