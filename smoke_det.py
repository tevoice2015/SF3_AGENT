import numpy as np
from sf3_agent.runtime.detector.registry import build_detector

det = build_detector({"backend": "mock"})
img = np.zeros((224, 384, 3), dtype=np.uint8)
snap = det.infer(img, frame_idx=12, time_ms=200.0)
print(snap.to_dict())
