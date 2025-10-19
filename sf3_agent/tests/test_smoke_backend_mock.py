# tests/smoke_backend_mock.py
import numpy as np

from sf3_agent.runtime.detector.registry import build_detector


def test_mock_conformance():
    det = build_detector({"backend": "mock"})
    img = np.zeros((224, 384, 3), dtype=np.uint8)
    dets = det.infer(img, frame_idx=12, time_ms=200.0)

    assert isinstance(dets, list)
    assert dets, "mock detector should return at least one detection"
    for d in dets:
        assert d.cls in {"fighter", "projectile"}
        assert d.cls not in {"p1", "p2", "hud"}
        x1, y1, x2, y2 = d.xyxy
        assert 0 <= x1 <= x2 <= 384
        assert 0 <= y1 <= y2 <= 224
        assert isinstance(d.conf, float)
        assert 0.0 <= d.conf <= 1.0


def test_mock_is_deterministic():
    det = build_detector({"backend": "mock"})
    img = np.zeros((224, 384, 3), dtype=np.uint8)
    s1 = det.infer(img, 10, 166.7)
    s2 = det.infer(img, 10, 166.7)
    assert s1 == s2
