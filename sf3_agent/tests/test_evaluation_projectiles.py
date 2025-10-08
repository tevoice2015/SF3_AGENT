import numpy as np
import cv2

from sf3_agent.testing.detection_tracking_evaluation import (
    EvaluationEngine,
    DetectionPrediction,
    FighterAnnotation,
    FrameAnnotation,
    TrackerPrediction,
)
from sf3_agent.runtime.main_loop import LoopConfig


class StubDetector:
    def __init__(self, detections):
        self._detections = detections
        self.calls = 0

    def detect(self, frame_bgr):
        idx = min(self.calls, len(self._detections) - 1)
        self.calls += 1
        return self._detections[idx]


class StubTracker:
    def __init__(self, predictions):
        self._predictions = predictions
        self.calls = 0

    def reset(self):
        self.calls = 0

    def update(self, frame_bgr, detections, frame_index):
        idx = min(self.calls, len(self._predictions) - 1)
        self.calls += 1
        return self._predictions[idx]


def _write_dummy_image(path, color=(0, 0, 0)):
    img = np.full((64, 96, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_projectile_detection_metrics(tmp_path):
    frame_path = tmp_path / "frame_proj.png"
    _write_dummy_image(frame_path)
    frame = FrameAnnotation(
        frame_index=0,
        character="ryu",
        image_path=frame_path,
        fighters=[
            FighterAnnotation("P1", (10, 10, 10, 10)),
            FighterAnnotation("P2", (30, 10, 10, 10)),
        ],
        projectiles=[
            # Un proyectil cerca del centro
            type("PAnn", (), {"bbox": (40, 20, 8, 8), "cls": "projectile"})(),
        ],
    )
    detector = StubDetector(
        [
            [
                DetectionPrediction((10, 10, 10, 10), 0.9, "fighter", 0),
                DetectionPrediction((30, 10, 10, 10), 0.8, "fighter", 0),
                DetectionPrediction((40, 20, 8, 8), 0.6, "projectile", 1),
            ]
        ]
    )
    tracker = StubTracker([TrackerPrediction((10, 10, 10, 10), (30, 10, 10, 10), True)])

    engine = EvaluationEngine([frame], detector, tracker, loop_config=LoopConfig())
    result = engine.run()

    # Fighters detecci�n correcta
    assert result.overall_detection.true_positives == 2
    # Proyectiles detecci�n correcta
    assert result.overall_projectile_detection.true_positives == 1
    assert result.overall_projectile_detection.false_positives == 0
    assert result.overall_projectile_detection.false_negatives == 0
