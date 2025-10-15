import numpy as np
from sf3_agent.runtime.detector.backends.mock import MockDetector


def test_mock_deterministic():
    H, W = 224, 384
    img = np.zeros((H, W, 3), dtype=np.uint8)
    det = MockDetector()
    snap1 = det.infer(img, frame_idx=10, time_ms=166.7)
    snap2 = det.infer(img, frame_idx=10, time_ms=166.7)
    assert snap1.to_dict() == snap2.to_dict()
