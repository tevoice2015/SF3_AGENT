from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict
from pathlib import Path
import sys

import numpy as np

try:
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.resolver import IdentityResolver
    from sf3_agent.identity.signature import (
        ColorSignature,
        PlayerSignature,
        SignaturePart,
    )
except ModuleNotFoundError:  # pragma: no cover
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.resolver import IdentityResolver
    from sf3_agent.identity.signature import (
        ColorSignature,
        PlayerSignature,
        SignaturePart,
    )


@dataclass(frozen=True)
class DummyDetection:
    bbox: tuple[float, float, float, float]


class DummyProvider:
    def __init__(self, mapping: Dict[DummyDetection, PlayerSignature]) -> None:
        self.mapping = mapping

    def parts_signature_for(self, det: DummyDetection) -> PlayerSignature:
        return self.mapping[det]


def _part(hist: tuple[float, ...]) -> SignaturePart:
    return SignaturePart(
        sv_median=(0.5, 0.5),
        bgr_median=(0.5, 0.5, 0.5),
        hist_h=hist,
        dominant_h_bin=int(np.argmax(hist)),
    )


def _player(
    torso: SignaturePart | None, pants: SignaturePart | None, fine: SignaturePart | None
) -> PlayerSignature:
    return PlayerSignature(torso=torso, pants=pants, fine=fine)


def _anchor() -> ColorSignature:
    part = _part((0.6, 0.3, 0.1))
    return ColorSignature(parts={"torso": part, "pants": part, "fine": part})


def test_mirror_low_delta_strict_infinite_penalizes_missing_parts() -> None:
    cfg = IdentityConfig(strict_policy="infinite")
    left = DummyDetection((10.0, 10.0, 20.0, 20.0))
    right = DummyDetection((30.0, 10.0, 20.0, 20.0))

    missing_part = _part((1.0, 0.0, 0.0))
    provider = DummyProvider(
        {
            left: _player(None, missing_part, missing_part),
            right: _player(missing_part, missing_part, missing_part),
        }
    )
    resolver = IdentityResolver(cfg, provider)
    sig_p1 = _anchor()
    sig_p2 = _anchor()

    _, _, debug = resolver.resolve(
        det_left=left,
        det_right=right,
        sig_p1=sig_p1,
        sig_p2=sig_p2,
        strict_mode=True,
        frame_width=384,
        frame_height=224,
        cooldown_left=0,
    )
    assert math.isinf(debug["mix_h1"])


def test_shape_bias_prefers_previous_assignment() -> None:
    cfg = IdentityConfig(strict_policy="penalty")
    left = DummyDetection((10.0, 10.0, 20.0, 20.0))
    right = DummyDetection((100.0, 100.0, 20.0, 20.0))
    full_part = _part((0.4, 0.4, 0.2))
    provider = DummyProvider(
        {
            left: _player(full_part, full_part, full_part),
            right: _player(full_part, full_part, full_part),
        }
    )
    resolver = IdentityResolver(cfg, provider)
    resolver._last_p1 = (10.0, 10.0, 20.0, 20.0)  # type: ignore[attr-defined]
    resolver._last_p2 = (100.0, 100.0, 20.0, 20.0)  # type: ignore[attr-defined]
    sig_p1 = _anchor()
    sig_p2 = _anchor()

    p1_det, p2_det, debug = resolver.resolve(
        left,
        right,
        sig_p1,
        sig_p2,
        strict_mode=False,
        frame_width=384,
        frame_height=224,
        cooldown_left=0,
    )
    assert p1_det is left
    assert p2_det is right
    assert debug["s_h1"] <= debug["s_h2"]


def test_debug_contains_mix_scores() -> None:
    cfg = IdentityConfig(strict_policy="penalty")
    left = DummyDetection((0.0, 0.0, 10.0, 10.0))
    right = DummyDetection((20.0, 0.0, 10.0, 10.0))
    part = _part((0.3, 0.4, 0.3))
    provider = DummyProvider(
        {
            left: _player(part, part, part),
            right: _player(part, part, part),
        }
    )
    resolver = IdentityResolver(cfg, provider)
    sig_p1 = _anchor()
    sig_p2 = _anchor()

    _, _, debug = resolver.resolve(
        left,
        right,
        sig_p1,
        sig_p2,
        strict_mode=False,
        frame_width=100,
        frame_height=100,
        cooldown_left=2,
    )
    assert "mix_h1" in debug and "mix_h2" in debug
    assert debug["cooldown_left"] == 2.0
