"""Round start detection based on black screen transitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(slots=True)
class RoundGateConfig:
    black_luma_threshold: float = 6.0
    black_ratio_threshold: float = 0.90
    black_min_frames: int = 30
    warmup_frames: int = 10
    first_round_hud_optional: bool = True


class RoundGate:
    """Detects round starts from black screen transitions and HUD resets."""

    def __init__(self, config: Optional[RoundGateConfig] = None) -> None:
        self.cfg = config or RoundGateConfig()
        self._black_run = 0
        self._in_black = False
        self._rounds_seen = 0
        self._just_started = False
        self._warmup_remaining = 0
        self._sampling_enabled = False
        self._pending_start = False

    @staticmethod
    def _is_black_frame(frame_bgr: np.ndarray, cfg: RoundGateConfig) -> bool:
        if frame_bgr is None:
            return False
        b = frame_bgr[:, :, 0].astype(np.float32, copy=False)
        g = frame_bgr[:, :, 1].astype(np.float32, copy=False)
        r = frame_bgr[:, :, 2].astype(np.float32, copy=False)
        y = 0.114 * b + 0.587 * g + 0.299 * r
        black_ratio = float(np.mean(y <= cfg.black_luma_threshold))
        return black_ratio >= cfg.black_ratio_threshold

    @staticmethod
    def _hud_confirms_new_round(hud) -> bool:
        if hud is None:
            return False
        try:
            hp_reset = (hud.hp_p1 >= 90.0) and (hud.hp_p2 >= 90.0)
            meter_reset = (hud.meter_p1 <= 5.0) and (hud.meter_p2 <= 5.0)
            return hp_reset and meter_reset
        except AttributeError:
            return False

    def update(self, frame_bgr: np.ndarray, hud_snapshot) -> None:
        """Process a new frame and optional HUD snapshot."""
        self._just_started = False
        started_this_frame = False

        is_black = self._is_black_frame(frame_bgr, self.cfg)

        if is_black:
            self._black_run += 1
            self._in_black = True
            self._sampling_enabled = False
            self._pending_start = False
            return

        if self._in_black:
            if self._black_run >= self.cfg.black_min_frames:
                allow = False
                if self._rounds_seen == 0 and self.cfg.first_round_hud_optional:
                    allow = True
                if not allow and self._hud_confirms_new_round(hud_snapshot):
                    allow = True
                if allow:
                    self._mark_new_round()
                    started_this_frame = True
                else:
                    self._pending_start = True
            self._black_run = 0
            self._in_black = False
        elif self._pending_start and self._hud_confirms_new_round(hud_snapshot):
            self._mark_new_round()
            started_this_frame = True
            self._pending_start = False

        if (
            not started_this_frame
            and self._rounds_seen == 0
            and not self._pending_start
            and self.cfg.first_round_hud_optional
            and not self._sampling_enabled
        ):
            self._mark_new_round()
            started_this_frame = True

        if not started_this_frame and self._warmup_remaining > 0:
            self._warmup_remaining -= 1

        self._sampling_enabled = self._warmup_remaining == 0 and not is_black

    def round_just_started(self) -> bool:
        return self._just_started

    def sampling_enabled(self) -> bool:
        return self._sampling_enabled

    def _mark_new_round(self) -> None:
        self._rounds_seen += 1
        self._just_started = True
        self._pending_start = False
        self._warmup_remaining = max(0, int(self.cfg.warmup_frames))
        self._sampling_enabled = self._warmup_remaining == 0
