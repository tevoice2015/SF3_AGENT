import numpy as np
from sf3_agent.runtime.detector.registry import build_detector
from sf3_agent.runtime.vision_provider_legacy_adapter import LegacyVisionProviderAdapter

det = build_detector({"backend": "mock"})
vp = LegacyVisionProviderAdapter(det)

img = np.zeros((224, 384, 3), dtype=np.uint8)

legacy_out = vp.detect_all(img, frame_idx=12, time_ms=200.0)

print(legacy_out)
# Esperado: lista de tuplas [(cls, conf, (x1,y1,x2,y2)), ...]
# p.ej.: [("fighter", 0.95, (38.4, 112.0, 115.2, 201.6)), ("projectile", 0.88, (...))]
