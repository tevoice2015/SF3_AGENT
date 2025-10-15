# tests/smoke_backend_mock.py
import numpy as np
from sf3_agent.runtime.detector.registry import build_detector


def test_mock_conformance():
    det = build_detector({"backend": "mock"})
    img = np.zeros((224, 384, 3), dtype=np.uint8)
    snap = det.infer(img, frame_idx=12, time_ms=200.0)
    d = snap.to_dict(nd=4)

    assert d["schema"] == "det.v1"
    assert tuple(d["image_size"]) == (384, 224)
    assert isinstance(d["detections"], list)

    for dd in d["detections"]:
        assert dd["cls"] in {"fighter", "projectile"}
        x1, y1, x2, y2 = dd["xyxy"]
        assert 0 <= x1 <= x2 <= 384
        assert 0 <= y1 <= y2 <= 224
        cx, cy, w, h = dd["cxcywh_norm"]
        for v in (cx, cy, w, h):
            assert 0.0 <= v <= 1.0


def test_mock_is_deterministic():
    det = build_detector({"backend": "mock"})
    img = np.zeros((224, 384, 3), dtype=np.uint8)
    s1 = det.infer(img, 10, 166.7).to_dict(4)
    s2 = det.infer(img, 10, 166.7).to_dict(4)
    assert s1 == s2
