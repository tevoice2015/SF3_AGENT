from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path
import sys

try:
    from sf3_agent.identity.features import LegacyFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.features import LegacyFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart


class DummyCropper:
    def __init__(self, mapping: dict[str, np.ndarray | None]) -> None:
        self.mapping = mapping

    def crop(self, det: object, part: str):
        return self.mapping.get(part)


class DummyColor:
    def __init__(
        self, hist: np.ndarray, sv: tuple[float, float], bgr: tuple[float, float, float]
    ) -> None:
        self._hist = hist
        self._sv = sv
        self._bgr = bgr

    def h_hist(self, roi):
        return self._hist

    def sv_mean(self, roi):
        return self._sv

    def bgr_mean(self, roi):
        return self._bgr


def test_feature_provider_normalizes_histogram_and_mode() -> None:
    roi = np.ones((2, 2, 3), dtype=np.uint8) * 10
    cropper = DummyCropper({"torso": roi, "pants": roi, "fine": roi})
    color = DummyColor(
        hist=np.array([2.0, 1.0, 1.0], dtype=np.float32),
        sv=(0.4, 0.8),
        bgr=(0.1, 0.2, 0.3),
    )
    provider = LegacyFeatureProvider(cropper=cropper, color=color)

    sig = provider.parts_signature_for(object())
    assert isinstance(sig, PlayerSignature)
    for part in ("torso", "pants", "fine"):
        part_sig = getattr(sig, part)
        assert isinstance(part_sig, SignaturePart)
        assert pytest.approx(sum(part_sig.hist_h), rel=1e-5) == 1.0
        assert part_sig.dominant_h_bin == 0
        assert part_sig.sv_median == (0.4, 0.8)
        assert part_sig.bgr_median == (0.1, 0.2, 0.3)


def test_feature_provider_handles_missing_parts() -> None:
    roi = np.zeros((4, 4, 3), dtype=np.uint8)
    cropper = DummyCropper({"torso": roi, "pants": roi, "fine": None})
    color = DummyColor(
        hist=np.array([0.0, 5.0], dtype=np.float32),
        sv=(0.2, 0.6),
        bgr=(0.5, 0.4, 0.3),
    )
    provider = LegacyFeatureProvider(cropper=cropper, color=color)

    sig = provider.parts_signature_for(object())
    assert isinstance(sig, PlayerSignature)
    assert isinstance(sig.torso, SignaturePart)
    assert isinstance(sig.pants, SignaturePart)
    assert sig.fine is None
