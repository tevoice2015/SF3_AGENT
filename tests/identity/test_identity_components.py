from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Dict, Tuple

import pytest

try:
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.sampler import GoodFrameSampler
    from sf3_agent.identity.signature import build_signature
    from sf3_agent.identity.tracker import IdentityService
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.config import IdentityConfig
    from sf3_agent.identity.sampler import GoodFrameSampler
    from sf3_agent.identity.signature import build_signature
    from sf3_agent.identity.tracker import IdentityService


@dataclass
class DummyDetection:
    conf: float
    bbox: Tuple[float, float, float, float]
    signature_parts: Dict[str, Dict[str, Tuple[float, ...]]] = field(
        default_factory=dict
    )


def make_detection(
    cx: float, cy: float, parts: Dict[str, Dict[str, Tuple[float, ...]]]
) -> DummyDetection:
    return DummyDetection(conf=0.9, bbox=(cx, cy, 40.0, 80.0), signature_parts=parts)


def test_sampling_good_frames_no_jump() -> None:
    config = IdentityConfig(
        anchor_min_samples=6,
        anchor_max_samples=8,
        anchor_min_conf=0.5,
        anchor_max_iou=0.5,
        jump_thresh=0.05,
    )
    sampler = GoodFrameSampler(config)
    width, height = 320.0, 240.0
    parts = {
        "torso": {
            "sv_mean": (0.5, 0.5),
            "bgr_mean": (10.0, 20.0, 30.0),
            "hist_h": (0.5, 0.5),
        },
        "pants": {
            "sv_mean": (0.4, 0.6),
            "bgr_mean": (15.0, 25.0, 35.0),
            "hist_h": (0.6, 0.4),
        },
        "fine": {
            "sv_mean": (0.6, 0.4),
            "bgr_mean": (12.0, 18.0, 22.0),
            "hist_h": (0.7, 0.3),
        },
    }

    diag = math.hypot(width, height)
    jump_limit = config.jump_thresh * diag

    cy = 120.0
    accepted = 0
    for idx in range(config.anchor_max_samples):
        delta = jump_limit * 0.4  # well below threshold
        det1 = make_detection(100.0, cy + idx * delta, parts)
        det2 = make_detection(200.0, cy + idx * delta, parts)
        if sampler.consider(det1, det2, width, height):
            accepted += 1

    # introduce jump larger than allowed; should be rejected
    jump_det1 = make_detection(100.0, cy + jump_limit * 2.0, parts)
    jump_det2 = make_detection(200.0, cy + jump_limit * 2.0, parts)
    assert not sampler.consider(jump_det1, jump_det2, width, height)

    assert accepted == config.anchor_max_samples
    assert sampler.enough()
    assert sampler.full()
    assert len(sampler.samples) == config.anchor_max_samples


def test_signature_aggregation_median_and_mode() -> None:
    samples = [
        {
            "torso": {
                "sv_mean": (0.30, 0.50),
                "bgr_mean": (10.0, 20.0, 30.0),
                "hist_h": (0.1, 0.2, 0.3),
            },
            "pants": {
                "sv_mean": (0.20, 0.40),
                "bgr_mean": (25.0, 30.0, 35.0),
                "hist_h": (0.3, 0.3, 0.4),
            },
            "fine": {
                "sv_mean": (0.10, 0.60),
                "bgr_mean": (12.0, 14.0, 16.0),
                "hist_h": (0.2, 0.5, 0.3),
            },
        },
        {
            "torso": {
                "sv_mean": (0.40, 0.60),
                "bgr_mean": (12.0, 22.0, 32.0),
                "hist_h": (0.0, 0.4, 0.1),
            },
            "pants": {
                "sv_mean": (0.50, 0.60),
                "bgr_mean": (26.0, 32.0, 36.0),
                "hist_h": (0.2, 0.4, 0.4),
            },
            "fine": {
                "sv_mean": (0.20, 0.30),
                "bgr_mean": (11.0, 15.0, 17.0),
                "hist_h": (0.1, 0.6, 0.3),
            },
        },
        {
            "torso": {
                "sv_mean": (0.60, 0.90),
                "bgr_mean": (14.0, 24.0, 34.0),
                "hist_h": (0.2, 0.1, 0.0),
            },
            "pants": {
                "sv_mean": (0.30, 0.50),
                "bgr_mean": (24.0, 29.0, 33.0),
                "hist_h": (0.1, 0.2, 0.7),
            },
            "fine": {
                "sv_mean": (0.40, 0.20),
                "bgr_mean": (13.0, 16.0, 19.0),
                "hist_h": (0.3, 0.4, 0.3),
            },
        },
    ]
    signature = build_signature(samples)
    torso = signature.parts["torso"]
    assert torso.sv_median == pytest.approx((0.40, 0.60))
    assert torso.bgr_median == pytest.approx((12.0, 22.0, 32.0))
    assert torso.dominant_h_bin == 1


def test_uniqueness_threshold_triggers_strict_mode() -> None:
    config = IdentityConfig(
        anchor_min_samples=2,
        anchor_max_samples=2,
        anchor_min_conf=0.1,
        anchor_max_iou=1.0,
        jump_thresh=1.0,
        u_delta=0.3,
    )
    service = IdentityService(config)
    width, height = 320.0, 240.0

    parts = {
        "torso": {
            "sv_mean": (0.5, 0.5),
            "bgr_mean": (10.0, 20.0, 30.0),
            "hist_h": (0.6, 0.4),
        },
        "pants": {
            "sv_mean": (0.4, 0.6),
            "bgr_mean": (15.0, 25.0, 35.0),
            "hist_h": (0.5, 0.5),
        },
        "fine": {
            "sv_mean": (0.6, 0.4),
            "bgr_mean": (12.0, 18.0, 22.0),
            "hist_h": (0.55, 0.45),
        },
    }

    for step in range(2):
        det1 = make_detection(100.0, 120.0 + step, parts)
        det2 = make_detection(220.0, 120.0 + step, parts)
        service.feed(det1, det2, width, height)

    assert service.strict_mode is True
    assert service.locked is True
    assert service.color_gap == pytest.approx(0.0)
