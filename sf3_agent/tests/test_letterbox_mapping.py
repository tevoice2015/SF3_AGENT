import numpy as np
from sf3_agent.runtime.detector.preprocess.letterbox import letterbox
from sf3_agent.runtime.detector.postprocess.mapping import model_to_frame_xyxy


def test_letterbox_roundtrip():
    H, W = 224, 384
    img = np.zeros((H, W, 3), dtype=np.uint8)
    imgsz = 640
    lb, meta = letterbox(img, imgsz)

    # Caja conocida en FRAME → compute su posición en MODEL (forward) y luego mapear de vuelta
    # forward manual: x_model = x*scale + pad_left
    scale = meta["scale"]
    left, top = meta["pad"]
    # caja en frame
    xyxy_f = np.array([[W * 0.2, H * 0.3, W * 0.5, H * 0.8]], dtype=np.float32)
    x1m = xyxy_f[:, 0] * scale + left
    y1m = xyxy_f[:, 1] * scale + top
    x2m = xyxy_f[:, 2] * scale + left
    y2m = xyxy_f[:, 3] * scale + top
    xyxy_m = np.stack([x1m, y1m, x2m, y2m], axis=1)

    # inverse mapping
    xyxy_back = model_to_frame_xyxy(xyxy_m, meta)
    assert np.allclose(xyxy_back, xyxy_f, atol=1.0)
