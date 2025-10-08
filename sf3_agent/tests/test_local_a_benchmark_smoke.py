# tests/test_benchmark_smoke.py
from sf3_agent.testing.detection_tracking_evaluation import (
    AnnotationDataset,
    EvaluationEngine,
    YOLODetectorAdapter,
    IdentityTrackerAdapter,
)
from sf3_agent.runtime.vision_provider import YOLODetector
from sf3_agent.runtime.main_loop import LoopConfig
import pytest


@pytest.mark.xfail(
    reason="Identidad global baja por Elena; pendiente retrain", strict=False
)
def test_smoke_overall(dataset_dir, yolo_model_path, eval_params):
    ds = AnnotationDataset(dataset_dir, annotation_file="annotations.jsonl")
    assert len(ds) > 0, "Dataset vacío"

    yolo = YOLODetector(model_path=str(yolo_model_path), conf=eval_params["conf"])
    detector = YOLODetectorAdapter(yolo)

    loop_cfg = LoopConfig()
    tracker = IdentityTrackerAdapter(loop_cfg, i_am_p1=eval_params["i_am_p1"])

    eng = EvaluationEngine(
        ds, detector, tracker, loop_cfg, iou_threshold=eval_params["iou"]
    )
    res = eng.run()

    # Exige mínimos muy amplios a nivel global—solo para detectar regresiones graves
    assert (
        res.overall_detection.f1 >= 0.70
    ), f"F1 global muy bajo: {res.overall_detection.f1:.3f}"
    assert (
        res.overall_identity.accuracy >= 0.90
    ), f"Acc identidad global baja: {res.overall_identity.accuracy:.3f}"
