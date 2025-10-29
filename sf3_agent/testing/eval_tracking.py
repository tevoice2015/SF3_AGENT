"""
eval_tracking.py

Evalúa el rendimiento del tracker/identidad cuadro a cuadro a partir de un
annotations.jsonl y una carpeta de imágenes PNG. Utiliza un detector YOLO
para suministrar detecciones al tracker y compara las cajas estimadas para
P1/P2 frente al ground-truth.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2

from sf3_agent.testing.detection_tracking_evaluation import (
    IdentityTrackerAdapter,
    YOLODetectorAdapter,
    TrackerPrediction,
)
from sf3_agent.runtime.vision_provider import YOLODetector
from sf3_agent.runtime.main_loop import LoopConfig


BBox = Sequence[float]


def load_annotations(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def iou_xywh(a: Optional[BBox], b: Optional[BBox]) -> Optional[float]:
    if a is None or b is None:
        return None
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0.0:
        return 0.0
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return inter / union


def to_int_bbox(bbox: Optional[Sequence[float]]) -> Optional[List[int]]:
    if bbox is None:
        return None
    return [int(round(v)) for v in bbox]


def bbox_to_str(bbox: Optional[Sequence[int]]) -> str:
    if bbox is None:
        return ""
    return json.dumps(list(int(v) for v in bbox))


def build_tracker_adapter(
    tracker_name: str, loop_cfg: LoopConfig, iam_side: str
) -> IdentityTrackerAdapter:
    tracker_key = tracker_name.strip().lower()
    if tracker_key != "legacy":
        raise ValueError(
            f"Tracker '{tracker_name}' no soportado todavía. Usa 'legacy'."
        )
    i_am_p1 = iam_side.strip().lower() != "p2"
    return IdentityTrackerAdapter(loop_cfg, i_am_p1=i_am_p1)


def _assess_identity(
    identity: str,
    pred_bbox: Optional[Sequence[float]],
    gt_bbox: Optional[Sequence[int]],
    other_gt_bbox: Optional[Sequence[int]],
    iou_thr: float,
) -> Dict[str, Any]:
    """
    Devuelve métricas parciales para una identidad concreta.
    """
    result: Dict[str, Any] = {
        "identity": identity,
        "status": "no_gt",
        "iou_self": None,
        "iou_other": None,
        "correct": 0,
        "misses": 0,
        "swaps": 0,
        "total_gt": 0,
    }
    if gt_bbox is None:
        return result

    result["total_gt"] = 1
    iou_self = iou_xywh(pred_bbox, gt_bbox)
    iou_other = (
        iou_xywh(pred_bbox, other_gt_bbox) if other_gt_bbox is not None else None
    )
    result["iou_self"] = iou_self if pred_bbox is not None else None
    result["iou_other"] = iou_other

    if pred_bbox is None:
        result["status"] = "miss"
        result["misses"] = 1
        return result

    if iou_self is not None and iou_self >= iou_thr:
        result["status"] = "correct"
        result["correct"] = 1
        return result

    if iou_other is not None and iou_other >= iou_thr:
        result["status"] = "swap"
        result["swaps"] = 1
        return result

    result["status"] = "miss"
    result["misses"] = 1
    return result


def evaluate_tracking(
    annotations: List[Dict[str, Any]],
    images_root: Path,
    detector: YOLODetectorAdapter,
    tracker: IdentityTrackerAdapter,
    iou_threshold: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    summary = {
        "total_gt": 0,
        "correct": 0,
        "misses": 0,
        "swaps": 0,
        "p1_iou_sum": 0.0,
        "p2_iou_sum": 0.0,
        "p1_iou_count": 0,
        "p2_iou_count": 0,
    }
    per_frame: List[Dict[str, Any]] = []

    current_sequence: Optional[str] = None

    for row in annotations:
        seq_id = str(row.get("sequence_id", "default"))
        if seq_id != current_sequence:
            tracker.reset()
            current_sequence = seq_id

        frame_idx = int(row.get("frame_index", 0))
        rel_image = row.get("image")
        if not rel_image:
            raise ValueError(f"Frame {frame_idx} no tiene 'image' en anotaciones.")
        img_path = (
            Path(rel_image)
            if Path(rel_image).is_absolute()
            else images_root / rel_image
        )
        if not img_path.exists():
            raise FileNotFoundError(f"No se encontró la imagen: {img_path}")
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"No se pudo decodificar la imagen: {img_path}")

        # Ground truth de fighters
        gt_map: Dict[str, List[int]] = {}
        for fighter in row.get("fighters", []) or []:
            ident = str(fighter.get("identity", "")).upper()
            bbox = fighter.get("bbox")
            if not ident or bbox is None:
                continue
            gt_map[ident] = [int(v) for v in bbox]
        gt_p1 = gt_map.get("P1")
        gt_p2 = gt_map.get("P2")

        det_predictions = detector.detect(image)
        tracker_pred: TrackerPrediction = tracker.update(
            image, det_predictions, frame_idx
        )

        pred_p1 = to_int_bbox(tracker_pred.bbox_p1)
        pred_p2 = to_int_bbox(tracker_pred.bbox_p2)

        p1_stats = _assess_identity(
            "P1", tracker_pred.bbox_p1, gt_p1, gt_p2, iou_threshold
        )
        p2_stats = _assess_identity(
            "P2", tracker_pred.bbox_p2, gt_p2, gt_p1, iou_threshold
        )

        summary["total_gt"] += p1_stats["total_gt"] + p2_stats["total_gt"]
        summary["correct"] += p1_stats["correct"] + p2_stats["correct"]
        summary["misses"] += p1_stats["misses"] + p2_stats["misses"]
        summary["swaps"] += p1_stats["swaps"] + p2_stats["swaps"]

        if p1_stats["iou_self"] is not None:
            summary["p1_iou_sum"] += float(p1_stats["iou_self"])
            summary["p1_iou_count"] += 1
        if p2_stats["iou_self"] is not None:
            summary["p2_iou_sum"] += float(p2_stats["iou_self"])
            summary["p2_iou_count"] += 1

        per_frame.append(
            {
                "sequence_id": seq_id,
                "frame_index": frame_idx,
                "image": rel_image,
                "p1_gt_bbox": gt_p1,
                "p1_pred_bbox": pred_p1,
                "p1_status": p1_stats["status"],
                "p1_iou": p1_stats["iou_self"],
                "p1_iou_other": p1_stats["iou_other"],
                "p2_gt_bbox": gt_p2,
                "p2_pred_bbox": pred_p2,
                "p2_status": p2_stats["status"],
                "p2_iou": p2_stats["iou_self"],
                "p2_iou_other": p2_stats["iou_other"],
                "tracker_inited": bool(tracker_pred.inited),
            }
        )

    return summary, per_frame


def write_results(
    outdir: Path,
    settings: Dict[str, Any],
    summary: Dict[str, Any],
    per_frame: List[Dict[str, Any]],
) -> None:
    ensure_dir(outdir)

    total_gt = summary.get("total_gt", 0)
    correct = summary.get("correct", 0)
    misses = summary.get("misses", 0)
    swaps = summary.get("swaps", 0)
    accuracy = (correct / total_gt) if total_gt else 0.0

    avg_iou_p1 = (
        summary["p1_iou_sum"] / summary["p1_iou_count"]
        if summary["p1_iou_count"]
        else 0.0
    )
    avg_iou_p2 = (
        summary["p2_iou_sum"] / summary["p2_iou_count"]
        if summary["p2_iou_count"]
        else 0.0
    )

    results = {
        "settings": settings,
        "summary": {
            "total_gt": total_gt,
            "correct": correct,
            "misses": misses,
            "swaps": swaps,
            "accuracy": accuracy,
            "avg_iou_p1": avg_iou_p1,
            "avg_iou_p2": avg_iou_p2,
            "frames_evaluated": len(per_frame),
        },
    }

    results_path = outdir / "tracking_results.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    csv_path = outdir / "tracking_per_frame.csv"
    header = [
        "sequence_id",
        "frame_index",
        "image",
        "p1_gt_bbox",
        "p1_pred_bbox",
        "p1_status",
        "p1_iou",
        "p1_iou_other",
        "p2_gt_bbox",
        "p2_pred_bbox",
        "p2_status",
        "p2_iou",
        "p2_iou_other",
        "tracker_inited",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in per_frame:
            writer.writerow(
                [
                    row["sequence_id"],
                    row["frame_index"],
                    row["image"],
                    bbox_to_str(row["p1_gt_bbox"]),
                    bbox_to_str(row["p1_pred_bbox"]),
                    row["p1_status"],
                    "" if row["p1_iou"] is None else f"{row['p1_iou']:.4f}",
                    "" if row["p1_iou_other"] is None else f"{row['p1_iou_other']:.4f}",
                    bbox_to_str(row["p2_gt_bbox"]),
                    bbox_to_str(row["p2_pred_bbox"]),
                    row["p2_status"],
                    "" if row["p2_iou"] is None else f"{row['p2_iou']:.4f}",
                    "" if row["p2_iou_other"] is None else f"{row['p2_iou_other']:.4f}",
                    int(row["tracker_inited"]),
                ]
            )

    print(
        f"\n[resumen] Accuracy={accuracy:.3f} correct={correct} misses={misses} swaps={swaps}"
    )
    print(f"[resumen] avg IoU P1={avg_iou_p1:.3f} | P2={avg_iou_p2:.3f}")
    print(f"[archivos] {results_path}")
    print(f"[archivos] {csv_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Evalúa identidad/tracking cuadro a cuadro usando YOLO + tracker."
    )
    ap.add_argument(
        "--images-root", required=True, help="Directorio base con las imágenes."
    )
    ap.add_argument("--ann", required=True, help="Ruta a annotations.jsonl.")
    ap.add_argument(
        "--yolo",
        required=True,
        help="Ruta al modelo YOLO (.pt) para generar detecciones por frame.",
    )
    ap.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confianza mínima YOLO (default 0.25).",
    )
    ap.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="Umbral IoU para considerar aciertos/swap (default 0.5).",
    )
    ap.add_argument(
        "--iam",
        choices=["p1", "p2"],
        default="p1",
        help="Perspectiva del tracker (p1/p2).",
    )
    ap.add_argument(
        "--tracker",
        default="legacy",
        help="Implementación de tracker a usar (legacy, ...).",
    )
    ap.add_argument(
        "--outdir",
        default="tracking_eval_out",
        help="Carpeta donde guardar resultados.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    images_root = Path(args.images_root).resolve()
    if not images_root.exists():
        raise FileNotFoundError(f"--images-root no existe: {images_root}")

    ann_path = Path(args.ann).resolve()
    if not ann_path.exists():
        raise FileNotFoundError(f"--ann no existe: {ann_path}")
    if not ann_path.is_file():
        raise ValueError(f"--ann debe ser un archivo: {ann_path}")

    annotations = load_annotations(ann_path)
    if not annotations:
        raise ValueError(f"annotations.jsonl vacío: {ann_path}")

    annotations.sort(
        key=lambda r: (
            str(r.get("sequence_id", "default")),
            int(r.get("frame_index", 0)),
            float(r.get("timestamp", 0.0) or 0.0),
        )
    )

    detector_backend = YOLODetector(model_path=args.yolo, conf=float(args.conf))
    detector = YOLODetectorAdapter(detector_backend)

    loop_cfg = LoopConfig()
    tracker_adapter = build_tracker_adapter(args.tracker, loop_cfg, args.iam)
    tracker_adapter.reset()

    summary, per_frame = evaluate_tracking(
        annotations=annotations,
        images_root=images_root,
        detector=detector,
        tracker=tracker_adapter,
        iou_threshold=float(args.iou),
    )

    settings = {
        "images_root": str(images_root),
        "ann": str(ann_path),
        "yolo": args.yolo,
        "conf": float(args.conf),
        "iou": float(args.iou),
        "iam": args.iam,
        "tracker": args.tracker,
    }
    write_results(Path(args.outdir), settings, summary, per_frame)


if __name__ == "__main__":
    main()
