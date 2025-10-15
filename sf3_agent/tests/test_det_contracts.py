from sf3_agent.domain.contracts import Detection, DetectionSnapshot


def test_det_serde_roundtrip():
    d = Detection(
        cls="fighter", conf=0.9, xyxy=(10, 20, 30, 40), cxcywh_norm=(0.2, 0.3, 0.1, 0.2)
    )
    s = DetectionSnapshot(
        frame_idx=1, time_ms=16.7, image_size=(384, 224), detections=(d,)
    )
    back = DetectionSnapshot.from_dict(s.to_dict())
    assert back == s
    assert back.SCHEMA == "det.v1"


def test_det_to_dict_rounding_stability():
    from sf3_agent.domain.contracts import Detection, DetectionSnapshot

    det = Detection(
        cls="fighter",
        conf=0.9500000000000001,
        xyxy=(38.400000000000006, 112.0, 115.19999999999999, 201.6),
        cxcywh_norm=(0.19999999999999998, 0.7, 0.2, 0.4),
    )
    snap = DetectionSnapshot(
        frame_idx=12, time_ms=200.0000000003, image_size=(384, 224), detections=(det,)
    )
    d = snap.to_dict(nd=4)
    assert d["detections"][0]["xyxy"] == [38.4, 112.0, 115.2, 201.6]
    assert d["detections"][0]["cxcywh_norm"] == [0.2, 0.7, 0.2, 0.4]
    assert d["detections"][0]["conf"] == 0.95
    assert d["time_ms"] == 200.0
