# -*- coding: utf-8 -*-
"""
Este test ejecuta el script real:
  python sf3_agent/testing/eval_detections.py --ann ... --images-root ... --yolo ... --conf 0.25 --iou 0.5 --outdir ...

y valida que las métricas de fighters NO caigan por debajo de los umbrales ideales.

Puedes sobreescribir rutas/umbrales vía variables de entorno:
- DET_ANN, DET_IMAGES_ROOT, DET_WEIGHTS, DET_OUTDIR
- DET_CONF (default 0.25), DET_IOU (default 0.5)
- DET_P_MIN (0.90), DET_R_MIN (0.90), DET_F1_MIN (0.90), DET_MIOU_MIN (0.75)
"""
import json
import os
import sys
import subprocess
from pathlib import Path

import pytest


@pytest.mark.slow
def test_eval_detections_cli_thresholds(tmp_path: Path):
    # ---- Rutas por defecto (ajustadas a tu repo) ----
    repo_root = (
        Path(__file__).resolve().parents[2]
    )  # .../ (raíz que contiene sf3_agent/)
    eval_script = repo_root / "sf3_agent" / "testing" / "eval_detections.py"

    ann = Path(os.environ.get("DET_ANN", repo_root / "captures" / "annotations.jsonl"))
    images_root = Path(os.environ.get("DET_IMAGES_ROOT", repo_root / "captures"))
    weights = Path(
        os.environ.get(
            "DET_WEIGHTS",
            r"C:\Users\Usuario\Documents\Programacion\YOLO\runs_v7\train19\weights\best.pt",
        )
    )
    outdir = Path(
        os.environ.get("DET_OUTDIR", repo_root / "captures" / "det_results_test")
    )

    conf = float(os.environ.get("DET_CONF", "0.25"))
    iou = float(os.environ.get("DET_IOU", "0.5"))

    p_min = float(os.environ.get("DET_P_MIN", "0.90"))
    r_min = float(os.environ.get("DET_R_MIN", "0.90"))
    f1_min = float(os.environ.get("DET_F1_MIN", "0.90"))
    miou_min = float(os.environ.get("DET_MIOU_MIN", "0.75"))

    # ---- Pre-chequeos / skips útiles ----
    if not eval_script.exists():
        pytest.skip(f"No se encontró el script: {eval_script}")
    if not ann.exists():
        pytest.skip(f"No se encontró annotations.jsonl: {ann}")
    if not images_root.exists():
        pytest.skip(f"No se encontró images_root: {images_root}")
    if not weights.exists():
        pytest.skip(f"No se encontraron pesos YOLO: {weights}")
    try:
        import ultralytics  # noqa: F401
    except Exception:
        pytest.skip("ultralytics no está instalado en el entorno de test")

    outdir.mkdir(parents=True, exist_ok=True)

    # ---- Ejecutar CLI ----
    cmd = [
        sys.executable,
        str(eval_script),
        "--ann",
        str(ann),
        "--images-root",
        str(images_root),
        "--yolo",
        str(weights),
        "--conf",
        str(conf),
        "--iou",
        str(iou),
        "--outdir",
        str(outdir),
    ]
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert (
        run.returncode == 0
    ), f"CLI falló.\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"

    # ---- Verificar salidas ----
    results_path = outdir / "results.json"
    per_frame_path = outdir / "per_frame.csv"
    assert results_path.exists(), f"No se generó {results_path}"
    assert per_frame_path.exists(), f"No se generó {per_frame_path}"

    # ---- Cargar resultados y validar umbrales ----
    with results_path.open("r", encoding="utf-8") as f:
        res = json.load(f)

    summary = res.get("summary", {})
    fighter = summary.get("fighter", {})
    num_frames = int(summary.get("num_frames", 0))

    assert num_frames > 0, "Dataset vacío (num_frames=0). Revisa --ann."

    prec = float(fighter.get("precision", 0.0))
    rec = float(fighter.get("recall", 0.0))
    f1 = float(fighter.get("f1", 0.0))
    miou = float(fighter.get("miou", 0.0))

    assert prec >= p_min, f"Precision {prec:.3f} < {p_min:.3f}"
    assert rec >= r_min, f"Recall {rec:.3f} < {r_min:.3f}"
    assert f1 >= f1_min, f"F1 {f1:.3f} < {f1_min:.3f}"
    assert miou >= miou_min, f"mIoU {miou:.3f} < {miou_min:.3f}"

    # (Opcional) Log amigable en caso de revisar en CI
    print(
        f"[OK] Fighters — P:{prec:.3f} R:{rec:.3f} F1:{f1:.3f} mIoU:{miou:.3f} | frames:{num_frames}"
    )
