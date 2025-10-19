import numpy as np
from sf3_agent.runtime.detector.backends.mock import MockDetector


def test_mock_deterministic():
    H, W = 224, 384
    img = np.zeros((H, W, 3), dtype=np.uint8)
    det = MockDetector()
    dets1 = det.infer(img, frame_idx=10, time_ms=166.7)
    dets2 = det.infer(img, frame_idx=10, time_ms=166.7)
    assert dets1 == dets2
