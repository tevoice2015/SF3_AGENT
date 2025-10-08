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
    cv2.rectangle(img, (10, 10), (20, 20), (255, 255, 255), -1)
    cv2.imwrite(str(path), img)


def test_evaluation_perfect_match(tmp_path):
    frame_path = tmp_path / "frame0.png"
    _write_dummy_image(frame_path)
    frame = FrameAnnotation(
        frame_index=0,
        character="ryu",
        image_path=frame_path,
        fighters=[
            FighterAnnotation("P1", (10, 10, 10, 10)),
            FighterAnnotation("P2", (30, 10, 10, 10)),
        ],
    )
    detector = StubDetector(
        [
            [
                DetectionPrediction((10, 10, 10, 10), 0.9, "fighter", 0),
                DetectionPrediction((30, 10, 10, 10), 0.8, "fighter", 0),
            ]
        ]
    )
    tracker = StubTracker([TrackerPrediction((10, 10, 10, 10), (30, 10, 10, 10), True)])

    engine = EvaluationEngine([frame], detector, tracker, loop_config=LoopConfig())
    result = engine.run()

    assert result.overall_detection.true_positives == 2
    assert result.overall_detection.false_positives == 0
    assert result.overall_identity.correct == 2
    assert result.overall_identity.swaps == 0
    assert result.overall_identity.misses == 0


def test_identity_swap_detected(tmp_path):
    frame_path = tmp_path / "frame_swap.png"
    _write_dummy_image(frame_path, (10, 0, 0))
    frame = FrameAnnotation(
        frame_index=0,
        character="chun",
        image_path=frame_path,
        fighters=[
            FighterAnnotation("P1", (12, 12, 10, 10)),
            FighterAnnotation("P2", (28, 12, 10, 10)),
        ],
    )
    detector = StubDetector(
        [
            [
                DetectionPrediction((12, 12, 10, 10), 0.9, "fighter", 0),
                DetectionPrediction((28, 12, 10, 10), 0.8, "fighter", 0),
            ]
        ]
    )
    tracker = StubTracker([TrackerPrediction((28, 12, 10, 10), (12, 12, 10, 10), True)])

    engine = EvaluationEngine([frame], detector, tracker, loop_config=LoopConfig())
    result = engine.run()

    assert result.overall_detection.true_positives == 2
    assert result.overall_identity.correct == 0
    assert result.overall_identity.swaps == 2
    assert result.overall_identity.misses == 0


def test_detection_false_positive_and_identity_miss(tmp_path):
    frame_path = tmp_path / "frame_fp.png"
    _write_dummy_image(frame_path, (0, 10, 0))
    frame = FrameAnnotation(
        frame_index=1,
        character="ken",
        image_path=frame_path,
        fighters=[
            FighterAnnotation("P1", (5, 5, 12, 12)),
            FighterAnnotation("P2", (25, 5, 12, 12)),
        ],
    )
    detector = StubDetector(
        [
            [
                DetectionPrediction((5, 5, 12, 12), 0.95, "fighter", 0),
                DetectionPrediction((25, 5, 12, 12), 0.9, "fighter", 0),
                DetectionPrediction((40, 40, 8, 8), 0.2, "fighter", 0),
            ]
        ]
    )
    tracker = StubTracker([TrackerPrediction((5, 5, 12, 12), None, True)])

    engine = EvaluationEngine([frame], detector, tracker, loop_config=LoopConfig())
    result = engine.run()

    assert result.overall_detection.true_positives == 2
    assert result.overall_detection.false_positives == 1
    assert result.overall_detection.false_negatives == 0
    assert result.overall_identity.correct == 1
    assert result.overall_identity.misses == 1
