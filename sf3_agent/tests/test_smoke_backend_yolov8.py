# tests/smoke_backend_yolov8.py
import os
import pytest
import numpy as np
from sf3_agent.runtime.detector.registry import build_detector

WEIGHTS = os.getenv(
    "SF3_WEIGHTS",
    r"C:\Users\Usuario\Documents\Programacion\YOLO\runs_v7\train19\weights\best.pt",
)


@pytest.mark.skipif(not os.path.exists(WEIGHTS), reason="No weights")
def test_yolov8_conformance():
    try:
        det = build_detector(
            {
                "backend": "yolov8",
                "weights": WEIGHTS,
                "device": "cpu",
                "imgsz": 384,
                "conf": 0.35,
                "iou": 0.45,
            }
        )
    except RuntimeError:
        pytest.skip("Ultralytics no instalado")

    img = np.zeros((224, 384, 3), dtype=np.uint8)
    snap = det.infer(img, 0, 0.0)
    d = snap.to_dict(4)
    assert d["schema"] == "det.v1"
    assert tuple(d["image_size"]) == (384, 224)
    for dd in d["detections"]:
        assert dd["cls"] in {"fighter", "projectile"}
        x1, y1, x2, y2 = dd["xyxy"]
        assert 0 <= x1 <= x2 <= 384
        assert 0 <= y1 <= y2 <= 224
        cx, cy, w, h = dd["cxcywh_norm"]
        for v in (cx, cy, w, h):
            assert 0.0 <= v <= 1.0
