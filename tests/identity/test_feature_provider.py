from __future__ import annotations
import numpy as np
import pytest
from pathlib import Path
import sys
from numpy.typing import NDArray

try:
    from sf3_agent.identity.features import LegacyFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart
except ModuleNotFoundError:  # pragma: no cover - direct invocation fallback
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.features import LegacyFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart


UInt8Array = NDArray[np.uint8]
FloatArray = NDArray[np.float32]


class DummyCropper:
    def __init__(self, mapping: dict[str, UInt8Array | None]) -> None:
        self.mapping = mapping

    def crop(self, det: object, part: str) -> UInt8Array | None:
        return self.mapping.get(part)


class DummyColor:
    def __init__(
        self, hist: FloatArray, sv: tuple[float, float], bgr: tuple[float, float, float]
    ) -> None:
        self._hist = hist
        self._sv = sv
        self._bgr = bgr

    def h_hist(self, roi: UInt8Array | None) -> FloatArray:
        return self._hist

    def sv_mean(self, roi: UInt8Array | None) -> tuple[float, float]:
        return self._sv

    def bgr_mean(self, roi: UInt8Array | None) -> tuple[float, float, float]:
        return self._bgr


def test_feature_provider_normalizes_histogram_and_mode() -> None:
    roi: UInt8Array = np.full((2, 2, 3), 10, dtype=np.uint8)
    cropper = DummyCropper({"torso": roi, "pants": roi, "fine": roi})
    hist: FloatArray = np.array([2.0, 1.0, 1.0], dtype=np.float32)
    color = DummyColor(hist=hist, sv=(0.4, 0.8), bgr=(0.1, 0.2, 0.3))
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
    roi: UInt8Array = np.zeros((4, 4, 3), dtype=np.uint8)
    cropper = DummyCropper({"torso": roi, "pants": roi, "fine": None})
    hist: FloatArray = np.array([0.0, 5.0], dtype=np.float32)
    color = DummyColor(hist=hist, sv=(0.2, 0.6), bgr=(0.5, 0.4, 0.3))
    provider = LegacyFeatureProvider(cropper=cropper, color=color)

    sig = provider.parts_signature_for(object())
    assert isinstance(sig, PlayerSignature)
    assert isinstance(sig.torso, SignaturePart)
    assert isinstance(sig.pants, SignaturePart)
    assert sig.fine is None
