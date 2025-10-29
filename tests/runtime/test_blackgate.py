from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from numpy.typing import NDArray

try:
    from sf3_agent.runtime.rounds.blackgate import RoundGate, RoundGateConfig
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.runtime.rounds.blackgate import RoundGate, RoundGateConfig


@dataclass
class DummyHUD:
    hp_p1: float
    hp_p2: float
    meter_p1: float
    meter_p2: float


def _frame_with_luma(
    value: float, shape: tuple[int, int] = (8, 8)
) -> NDArray[np.uint8]:
    pixel: NDArray[np.uint8] = np.array([value, value, value], dtype=np.uint8)
    frame: NDArray[np.uint8] = np.tile(pixel, (shape[0], shape[1], 1))
    return frame


def test_blackgate_first_round_without_hud() -> None:
    cfg = RoundGateConfig(black_min_frames=3, warmup_frames=2)
    gate = RoundGate(cfg)

    black = _frame_with_luma(0)
    bright = _frame_with_luma(200)

    # Consume required black frames.
    for _ in range(cfg.black_min_frames):
        gate.update(black, None)
        assert not gate.round_just_started()
        assert not gate.sampling_enabled()

    # Exit black without HUD: first round should be accepted.
    gate.update(bright, None)
    assert gate.round_just_started()
    assert not gate.sampling_enabled()

    # Warmup frames still block sampling.
    gate.update(bright, None)
    assert not gate.round_just_started()
    assert not gate.sampling_enabled()
    gate.update(bright, None)
    assert gate.sampling_enabled()


def test_blackgate_next_rounds_require_hud() -> None:
    cfg = RoundGateConfig(black_min_frames=2, warmup_frames=1)
    gate = RoundGate(cfg)
    black = _frame_with_luma(0)
    bright = _frame_with_luma(255)

    # First round start
    for _ in range(cfg.black_min_frames):
        gate.update(black, None)
    gate.update(bright, None)
    assert gate.round_just_started()

    # Cool down frame
    gate.update(bright, None)

    # Second black run without HUD confirmation should not trigger.
    for _ in range(cfg.black_min_frames):
        gate.update(black, None)
    gate.update(bright, None)
    assert not gate.round_just_started()

    # Provide HUD confirming reset.
    hud = DummyHUD(hp_p1=100.0, hp_p2=100.0, meter_p1=0.0, meter_p2=0.0)
    gate.update(bright, hud)
    assert gate.round_just_started()
