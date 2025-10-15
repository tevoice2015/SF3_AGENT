# tests/smoke_adapter_legacy.py
import numpy as np
from types import SimpleNamespace
from sf3_agent.runtime.detector.registry import build_detector
from sf3_agent.runtime.vision_provider_legacy_adapter import LegacyVisionProviderAdapter


def test_adapter_formats():
    det = build_detector({"backend": "mock"})
    adapter = LegacyVisionProviderAdapter(det)
    vis = SimpleNamespace(
        frame_bgr=np.zeros((224, 384, 3), dtype=np.uint8), frame_idx=12, time_ms=200.0
    )
    dets = adapter.detect(vis)  # esperado: [((x,y,w,h), conf), ...] solo fighters
    dets_all = adapter.detect_all(
        vis
    )  # esperado: [{"cls","cls_id","conf","bb"(XYWH)}, ...]
    assert isinstance(dets, list)
    assert all(isinstance(p, tuple) and len(p) == 2 for p in dets)
    if dets:
        (x, y, w, h), conf = dets[0]
        assert all(isinstance(v, int) for v in (x, y, w, h))
    assert isinstance(dets_all, list)
    if dets_all:
        keys = {"cls", "cls_id", "conf", "bb"}
        assert set(dets_all[0]).issuperset(keys)
        x, y, w, h = dets_all[0]["bb"]
        assert all(isinstance(v, (int, float)) for v in (x, y, w, h))
