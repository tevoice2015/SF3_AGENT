"""Testing utilities for offline evaluation of detectors, trackers, and scripted scenarios."""

from .detection_tracking_evaluation import (
    AnnotationDataset,
    DetectionMetrics,
    IdentityMetrics,
    EvaluationResult,
    EvaluationEngine,
    DetectionPrediction,
    TrackerPrediction,
    YOLODetectorAdapter,
    IdentityTrackerAdapter,
)
from .scripted_scenario import (
    ScriptedScenarioBuilder,
    DualScriptRunner,
    MatchScript,
    ScriptedPhase,
    ScriptedAction,
    build_full_character_rotation,
)

__all__ = [
    "AnnotationDataset",
    "DetectionMetrics",
    "IdentityMetrics",
    "EvaluationResult",
    "EvaluationEngine",
    "DetectionPrediction",
    "TrackerPrediction",
    "YOLODetectorAdapter",
    "IdentityTrackerAdapter",
    "ScriptedScenarioBuilder",
    "DualScriptRunner",
    "MatchScript",
    "ScriptedPhase",
    "ScriptedAction",
    "build_full_character_rotation",
]
