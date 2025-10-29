# sf3_agent/testing/cli_evaluate_detector_and_tracker.py
from pathlib import Path
import argparse
import json
from csv import DictWriter

from sf3_agent.testing.detection_tracking_evaluation import (
    AnnotationDataset,
    EvaluationEngine,
    YOLODetectorAdapter,
    IdentityTrackerAdapter,
)
from sf3_agent.runtime.vision_provider import YOLODetector
from sf3_agent.runtime.main_loop import LoopConfig


def _write_csv(path: Path, rows: list, header: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate detector+tracker over an AnnotationDataset"
    )
    ap.add_argument(
        "--dataset", required=True, help="Carpeta con annotations.jsonl e imágenes"
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Ruta al .pt de YOLO (fighters y opcional projectile)",
    )
    ap.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold para matching (default 0.5)",
    )
    ap.add_argument(
        "--conf", type=float, default=0.25, help="Confianza mínima YOLO (default 0.25)"
    )
    ap.add_argument(
        "--iam_p1", action="store_true", help="Perspectiva P1 para el tracker"
    )
    ap.add_argument(
        "--json_out", default="evaluation_result.json", help="Ruta del JSON de salida"
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    assert dataset_dir.exists(), f"Dataset no existe: {dataset_dir}"
    assert (
        dataset_dir / "annotations.jsonl"
    ).exists(), f"No se encontró annotations.jsonl en {dataset_dir}"

    # 1) Dataset anotado
    ds = AnnotationDataset(dataset_dir, annotation_file="annotations.jsonl")

    # 2) Detector (wrapper YOLO) + adaptador
    yolo = YOLODetector(model_path=args.model, conf=args.conf)
    detector = YOLODetectorAdapter(yolo)

    # 3) Tracker + configuración (ajusta retratos HUD aquí si los usas)
    loop_cfg = LoopConfig()
    # Ejemplo (si tuvieras las ROIs):
    # loop_cfg.portrait_p1 = (x1, y1, x2, y2)
    # loop_cfg.portrait_p2 = (x1, y1, x2, y2)
    tracker = IdentityTrackerAdapter(loop_cfg, i_am_p1=bool(args.iam_p1))

    # 4) Evaluación
    engine = EvaluationEngine(
        dataset=ds,
        detector=detector,
        tracker=tracker,
        loop_config=loop_cfg,
        iou_threshold=args.iou,
    )
    res = engine.run()

    # 5) Resumen por consola
    d = res.overall_detection
    p = res.overall_projectile_detection
    i = res.overall_identity

    print("\n=== DETECTION (fighters) ===")
    print(f"TP={d.true_positives}  FP={d.false_positives}  FN={d.false_negatives}")
    print(
        f"Precision={d.precision:.3f}  Recall={d.recall:.3f}  F1={d.f1:.3f}  mIoU={d.mean_iou:.3f}"
    )

    proj_total = p.true_positives + p.false_negatives
    if proj_total == 0:
        print("\n=== DETECTION (projectiles) ===")
        print("No hay muestras de proyectiles en el dataset (N/A).")
    else:
        print("\n=== DETECTION (projectiles) ===")
        print(f"TP={p.true_positives}  FP={p.false_positives}  FN={p.false_negatives}")
        print(
            f"Precision={p.precision:.3f}  Recall={p.recall:.3f}  F1={p.f1:.3f}  mIoU={p.mean_iou:.3f}"
        )

    print("\n=== IDENTITY (P1/P2) ===")
    print(
        f"Correct={i.correct}  Total={i.total}  Swaps={i.swaps}  Misses={i.misses}  Acc={i.accuracy:.3f}"
    )

    if res.by_character:
        print("\n--- Per-character ---")
        for ch, met in sorted(res.by_character.items()):
            md = met.detection
            mi = met.identity
            mp = met.projectile_detection
            proj_text = (
                "N/A"
                if (mp.true_positives + mp.false_negatives) == 0
                else f"{mp.f1:.3f}"
            )
            print(
                f"[{ch}] detF1={md.f1:.3f} idAcc={mi.accuracy:.3f} projF1={proj_text}"
            )

    # 6) Guardar JSON con todos los contadores (incluye per_frame)
    payload = {
        "overall_detection": d.__dict__,
        "overall_projectile_detection": p.__dict__,
        "overall_identity": i.__dict__,
        "by_character": {
            ch: {
                "detection": met.detection.__dict__,
                "identity": met.identity.__dict__,
                "projectile_detection": met.projectile_detection.__dict__,
            }
            for ch, met in res.by_character.items()
        },
        "per_frame": [
            {
                "frame_index": r.frame_index,
                "image": r.image,
                "p1_character": r.p1_character,
                "p2_character": r.p2_character,
                "gt_fighters": r.gt_fighters,
                "det_fighters": r.det_fighters,
                "fn_fighters": r.fn_fighters,
                "fp_fighters": r.fp_fighters,
                "mean_iou_matched": r.mean_iou_matched,
                "id_miss": bool(r.id_miss),
                "id_swap": bool(r.id_swap),
                "notes": r.notes,
            }
            for r in getattr(res, "per_frame", [])
        ],
    }
    out_json = Path(args.json_out)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nGuardado: {out_json.resolve()}")

    # 7) CSVs por-frame, FN y Misses (siempre)
    out_dir = out_json.parent if str(out_json.parent) not in ("", ".") else Path.cwd()
    per_frame_csv = out_dir / (out_json.stem + "_per_frame.csv")
    fn_csv = out_dir / (out_json.stem + "_fn_frames.csv")
    miss_csv = out_dir / (out_json.stem + "_identity_misses.csv")

    header = [
        "frame_index",
        "image",
        "p1_character",
        "p2_character",
        "gt_fighters",
        "det_fighters",
        "fn_fighters",
        "fp_fighters",
        "mean_iou_matched",
        "id_miss",
        "id_swap",
        "notes",
    ]

    rows = []
    fn_rows = []
    miss_rows = []
    for r in getattr(res, "per_frame", []):
        row = {
            "frame_index": r.frame_index,
            "image": r.image or "",
            "p1_character": r.p1_character or "",
            "p2_character": r.p2_character or "",
            "gt_fighters": r.gt_fighters,
            "det_fighters": r.det_fighters,
            "fn_fighters": r.fn_fighters,
            "fp_fighters": r.fp_fighters,
            "mean_iou_matched": (
                "" if r.mean_iou_matched is None else f"{r.mean_iou_matched:.4f}"
            ),
            "id_miss": int(bool(r.id_miss)),
            "id_swap": int(bool(r.id_swap)),
            "notes": r.notes or "",
        }
        rows.append(row)
        if r.fn_fighters > 0:
            fn_rows.append(row)
        if r.id_miss:
            miss_rows.append(row)

    _write_csv(per_frame_csv, rows, header)
    _write_csv(fn_csv, fn_rows, header)
    _write_csv(miss_csv, miss_rows, header)

    print("\nPer-frame CSV:")
    print(f"  - TODO: {per_frame_csv}")
    print(f"  - FN frames: {fn_csv}  (n={len(fn_rows)})")
    print(f"  - Miss frames: {miss_csv}  (n={len(miss_rows)})")


if __name__ == "__main__":
    main()
