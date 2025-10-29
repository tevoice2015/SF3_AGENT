from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Optional

try:
    from sf3_agent.identity.features import CachingFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart
except ModuleNotFoundError:  # pragma: no cover - fallback for direct test invocation
    ROOT = Path(__file__).resolve().parents[2]
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from sf3_agent.identity.features import CachingFeatureProvider
    from sf3_agent.identity.signature import PlayerSignature, SignaturePart


@dataclass
class DummyDetection:
    det_id: int


class RecordingProvider:
    def __init__(self) -> None:
        self.calls: int = 0
        self.last_frame_id: Optional[int] = None

    def set_frame_id(self, frame_id: int) -> None:
        self.last_frame_id = frame_id

    def parts_signature_for(self, det: DummyDetection) -> PlayerSignature:
        self.calls += 1
        value = float(self.calls)
        part = SignaturePart(
            sv_median=(value, value),
            bgr_median=(value, value, value),
            hist_h=(1.0,),
            dominant_h_bin=0,
        )
        return PlayerSignature(torso=part, pants=None, fine=None)


def test_caching_provider_caches_per_frame() -> None:
    base = RecordingProvider()
    provider = CachingFeatureProvider(base=base, max_items=8)

    det = DummyDetection(det_id=101)

    provider.set_frame_id(1)
    first = provider.parts_signature_for(det)
    second = provider.parts_signature_for(det)

    assert first is second
    assert base.calls == 1
    assert provider.cache_hits == 1
    assert provider.cache_misses == 1

    provider.set_frame_id(2)
    third = provider.parts_signature_for(det)

    assert third is not first
    assert base.calls == 2
    assert provider.cache_hits == 1
    assert provider.cache_misses == 2
