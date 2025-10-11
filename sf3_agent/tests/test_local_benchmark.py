# tests/test_local_benchmark.py
import os
import pytest

from sf3_agent.testing.detection_tracking_evaluation import (
    AnnotationDataset,
    EvaluationEngine,
    YOLODetectorAdapter,
    IdentityTrackerAdapter,
)
from sf3_agent.runtime.vision_provider import YOLODetector
from sf3_agent.runtime.main_loop import LoopConfig

# --- Umbrales por personaje (puedes afinarlos) ---
# Prioriza escenarios "difíciles": Ibuki, Elena, Chun
DEFAULT_THRESHOLDS = {
    "ryu": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # hadouken
    "ken": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # hadouken
    "chun": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # kikouken
    "akuma": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # gohadouken
    "dudley": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),  # sin proyectil
    "elena": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "ibuki": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # kunai
    "makoto": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "necro": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "oro": dict(
        det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60
    ),  # fireball/oni yanma
    "q": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "remy": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # sonic boom/low
    "sean": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60),  # hadou-burst
    "alex": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "hugo": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "urien": dict(
        det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.60
    ),  # metallic sphere
    "yang": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "yun": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
    "twelve": dict(det_f1_min=0.95, id_acc_min=0.90, proj_f1_min=0.00),
}


def _load_thresholds():
    # Permite override por ENV, ej:
    # EVAL_THR_IBUKI="det=0.8,id=0.93,proj=0.65"
    thr = {k: v.copy() for k, v in DEFAULT_THRESHOLDS.items()}
    for name in thr.keys():
        env = os.getenv(f"EVAL_THR_{name.upper()}")
        if not env:
            continue
        parts = {
            kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in env.split(",")
        }
        if "det" in parts:
            thr[name]["det_f1_min"] = parts["det"]
        if "id" in parts:
            thr[name]["id_acc_min"] = parts["id"]
        if "proj" in parts:
            thr[name]["proj_f1_min"] = parts["proj"]
    return thr


# --- Parametrización de personajes a auditar ---
# PARAM_CHARS = ["ibuki", "elena", "chun"]
PARAM_CHARS = [
    pytest.param("ryu", id="ryu"),
    pytest.param("ken", id="ken"),
    pytest.param("chun", id="chun"),
    pytest.param("akuma", id="akuma"),
    pytest.param("dudley", id="dudley"),
    pytest.param("elena", id="elena"),
    pytest.param("ibuki", id="ibuki"),
    pytest.param("makoto", id="makoto"),
    pytest.param("necro", id="necro"),
    pytest.param("oro", id="oro"),
    pytest.param("q", id="q"),
    pytest.param("remy", id="remy"),
    pytest.param("sean", id="sean"),
    pytest.param("alex", id="alex"),
    pytest.param("hugo", id="hugo"),
    pytest.param("urien", id="urien"),
    pytest.param("yang", id="yang"),
    pytest.param("yun", id="yun"),
    pytest.param("twelve", id="twelve"),
]


@pytest.mark.xfail(
    reason="Nuevo metodo para identidad requiere ancla de inicio de round con continuidad",
    strict=False,
)
@pytest.mark.parametrize("character", PARAM_CHARS)
def test_benchmark_character(dataset_dir, yolo_model_path, eval_params, character):
    thresholds = _load_thresholds()[character]

    # 1) Subset del dataset por personaje
    ds = AnnotationDataset(
        dataset_dir, annotation_file="annotations.jsonl", character_filter=character
    )

    # Fail suave si no hay frames de ese personaje en el dataset actual
    if len(ds) == 0:
        pytest.skip(f"No hay anotaciones para {character} en {dataset_dir}")

    # 2) Detector YOLO y adaptador
    yolo = YOLODetector(model_path=str(yolo_model_path), conf=eval_params["conf"])
    detector = YOLODetectorAdapter(yolo)

    # 3) Tracker (usa tus defaults/ROIs si ya los tienes)
    loop_cfg = LoopConfig()
    # Ejemplo: si usas ROIs de retratos, setéalos aquí:
    # loop_cfg.portrait_p1 = (16, 16, 64, 64)
    # loop_cfg.portrait_p2 = (320, 16, 368, 64)
    tracker = IdentityTrackerAdapter(loop_cfg, i_am_p1=eval_params["i_am_p1"])

    # 4) EvaluationEngine
    engine = EvaluationEngine(
        dataset=ds,
        detector=detector,
        tracker=tracker,
        loop_config=loop_cfg,
        iou_threshold=eval_params["iou"],
    )
    result = engine.run()

    det = result.by_character[character].detection
    ident = result.by_character[character].identity
    proj = result.by_character[character].projectile_detection

    # 5) Asserts con mensajes diagnósticos
    assert det.f1 >= thresholds["det_f1_min"], (
        f"[{character}] Detection F1={det.f1:.3f} < {thresholds['det_f1_min']} "
        f"(P={det.precision:.3f} R={det.recall:.3f} mIoU={det.mean_iou:.3f})"
    )

    assert ident.accuracy >= thresholds["id_acc_min"], (
        f"[{character}] Identity Acc={ident.accuracy:.3f} < {thresholds['id_acc_min']} "
        f"(correct={ident.correct} total={ident.total} swaps={ident.swaps} misses={ident.misses})"
    )

    # Si tu modelo aún no detecta projectile, este bloque no debe romper el test: tolera total=0
    if proj.total > 0:
        assert proj.f1 >= thresholds["proj_f1_min"], (
            f"[{character}] Projectile F1={proj.f1:.3f} < {thresholds['proj_f1_min']} "
            f"(P={proj.precision:.3f} R={proj.recall:.3f})"
        )
