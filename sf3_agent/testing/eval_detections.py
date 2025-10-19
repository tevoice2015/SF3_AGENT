"""
eval_detections.py

Evaluate object detection (fighters/projectiles) using annotations.jsonl and
either (a) predictions.jsonl or (b) a YOLOv8 weights file (if ultralytics is installed).

Usage examples:
  # From predictions (recommended for reproducibility)
  python eval_detections.py --ann annotations.jsonl --images-root /path/to/captures --preds preds.jsonl

  # Run YOLO directly (requires ultralytics installed)
  python eval_detections.py --ann annotations.jsonl --images-root /path/to/captures --yolo weights.pt --conf 0.25

Outputs:
  - results.json  : global and per-character metrics
  - per_frame.csv : per-frame TP/FP/FN counts and mIoU of matches
"""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from typing import List, Dict, Any, Tuple

# -------------- Utilities --------------


def iou_xywh(a: List[float], b: List[float]) -> float:
    """IoU for [x,y,w,h] boxes (pixel coords)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def greedy_match(
    gts: List[Dict[str, Any]], preds: List[Dict[str, Any]], iou_thr: float
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    Greedy IoU matching.
    Returns:
      matches: list of (gt_idx, pred_idx, iou)
      unmatched_gt: indices of gt not matched
      unmatched_pred: indices of preds not matched
    """
    if not gts or not preds:
        return [], list(range(len(gts))), list(range(len(preds)))
    # Build IoU matrix
    ious = []
    for gi, g in enumerate(gts):
        row = []
        for pi, p in enumerate(preds):
            row.append(iou_xywh(g["bbox"], p["bbox"]))
        ious.append(row)

    used_gt = set()
    used_pred = set()
    matches = []
    # flatten sorted by IoU desc
    pairs = sorted(
        [(gi, pi, ious[gi][pi]) for gi in range(len(gts)) for pi in range(len(preds))],
        key=lambda x: x[2],
        reverse=True,
    )
    for gi, pi, iou in pairs:
        if iou < iou_thr:
            break
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append((gi, pi, iou))

    unmatched_gt = [i for i in range(len(gts)) if i not in used_gt]
    unmatched_pred = [i for i in range(len(preds)) if i not in used_pred]
    return matches, unmatched_gt, unmatched_pred


def f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# -------------- I/O --------------


def read_annotations(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append(obj)
    return rows


def read_predictions(path: str) -> Dict[str, List[Dict[str, Any]]]:
    """
    Predictions JSONL format (per line):
      {
        "image": "images/ken_000000.png",
        "preds": [
          {"bbox":[x,y,w,h], "score":0.91, "class":"fighter"},
          {"bbox":[x,y,w,h], "score":0.77, "class":"projectile"}
        ]
      }
    Returns dict keyed by image relative path -> list of preds.
    """
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj["image"]
            m[key] = obj.get("preds", [])
    return m


def run_yolo_predictions(
    ann_rows: List[Dict[str, Any]], images_root: str, weights: str, conf: float
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Run YOLOv8 via ultralytics if available. Returns predictions dict.
    """
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "ultralytics is not installed. Use --preds mode or install ultralytics."
        ) from e

    model = YOLO(weights)
    results_map = {}

    # Build list of absolute image paths and mapping back to relative keys
    tasks = []
    for row in ann_rows:
        rel = row["image"]
        abspath = (
            os.path.join(images_root, rel) if rel and not os.path.isabs(rel) else rel
        )
        tasks.append((rel, abspath))

    # Batch predict (ultralytics accepts list of paths)
    abs_list = [abspath for _, abspath in tasks]
    preds = model.predict(abs_list, conf=conf, verbose=False)

    # We will assume class 0 = fighter, 1 = projectile if your model follows that.
    # Otherwise, remap below based on model.names.
    class_names = (
        getattr(model.model, "names", None) or getattr(model, "names", None) or {}
    )

    def name_for(cls_id: int) -> str:
        n = (
            class_names.get(int(cls_id), str(cls_id))
            if isinstance(class_names, dict)
            else str(cls_id)
        )
        # try to normalize common spellings
        n_low = str(n).lower()
        if "fight" in n_low:
            return "fighter"
        if (
            "proj" in n_low
            or "fireball" in n_low
            or "aegis" in n_low
            or "kunai" in n_low
        ):
            return "projectile"
        # fallback
        return n_low

    for (rel, abspath), r in zip(tasks, preds):
        frame_preds = []
        for b in r.boxes:
            # xywh or xyxy? Ultralyics uses xyxy by default; convert to xywh
            try:
                xyxy = b.xyxy[0].tolist()
                x1, y1, x2, y2 = xyxy
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                bbox = [float(x1), float(y1), float(w), float(h)]
            except Exception:
                # fallback if xywh available
                xywh = b.xywh[0].tolist()
                bbox = [
                    float(xywh[0] - xywh[2] / 2),
                    float(xywh[1] - xywh[3] / 2),
                    float(xywh[2]),
                    float(xywh[3]),
                ]
            score = float(b.conf[0]) if getattr(b, "conf", None) is not None else 1.0
            cls_id = int(b.cls[0]) if getattr(b, "cls", None) is not None else 0
            cls_name = name_for(cls_id)
            frame_preds.append({"bbox": bbox, "score": score, "class": cls_name})
        results_map[rel] = frame_preds
    return results_map


# -------------- Evaluation --------------


def eval_one_frame(
    gt_row: Dict[str, Any],
    preds: List[Dict[str, Any]],
    iou_thr: float,
    target_class: str,
) -> Dict[str, Any]:
    """
    Evaluate a single frame for one target class ('fighter' or 'projectile').
    Returns frame metrics dict.
    """
    # Normalize GTs
    if target_class == "fighter":
        gts_all = gt_row.get("fighters", [])
    else:
        gts_all = gt_row.get("projectiles", [])
    gts = [
        {"bbox": g.get("bbox")}
        for g in gts_all
        if isinstance(g.get("bbox"), (list, tuple)) and len(g.get("bbox")) == 4
    ]

    # Filter predictions by target_class
    preds_cls = [p for p in preds if (p.get("class") or "fighter") == target_class]

    matches, unmatched_gt, unmatched_pred = greedy_match(gts, preds_cls, iou_thr)

    tp = len(matches)
    fp = len(unmatched_pred)
    fn = len(unmatched_gt)
    ious = [m[2] for m in matches]
    miou = sum(ious) / len(ious) if ious else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "miou": miou,
        "n_gt": len(gts),
        "n_pred": len(preds_cls),
    }


def aggregate_metrics(per_frame: List[Dict[str, Any]]) -> Dict[str, float]:
    tp = sum(x["tp"] for x in per_frame)
    fp = sum(x["fp"] for x in per_frame)
    fn = sum(x["fn"] for x in per_frame)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1(precision, recall),
        "miou": sum((x["miou"] for x in per_frame if not math.isnan(x["miou"])))
        / max(1, len(per_frame)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, help="Path to annotations.jsonl")
    ap.add_argument(
        "--images-root",
        required=True,
        help="Root folder that contains the 'images/...' referenced in annotations",
    )
    ap.add_argument("--preds", help="Path to predictions.jsonl (if not using --yolo)")
    ap.add_argument("--yolo", help="YOLOv8 weights path (alternative to --preds)")
    ap.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for YOLO inference",
    )
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for matching")
    ap.add_argument("--outdir", default="det_eval_out", help="Output directory")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    ann_rows = read_annotations(args.ann)

    # Build predictions map
    if args.preds:
        preds_map = read_predictions(args.preds)
    elif args.yolo:
        preds_map = run_yolo_predictions(
            ann_rows, args.images_root, args.yolo, args.conf
        )
    else:
        raise SystemExit("Provide either --preds or --yolo")

    # Evaluate for both classes
    per_frame_fighter = []
    per_frame_projectile = []

    # For per-character aggregation
    fighter_by_char = defaultdict(list)
    projectile_by_char = defaultdict(list)

    missing_images = 0
    for row in ann_rows:
        rel_img = row.get("image")
        # Basic check images exist (optional; doesn't break evaluation if missing)
        abs_img = (
            os.path.join(args.images_root, rel_img)
            if rel_img and not os.path.isabs(rel_img)
            else rel_img
        )
        if not (abs_img and os.path.exists(abs_img)):
            missing_images += 1

        preds = preds_map.get(rel_img, [])

        f_metrics = eval_one_frame(row, preds, args.iou, "fighter")
        p_metrics = eval_one_frame(row, preds, args.iou, "projectile")

        per_frame_fighter.append(f_metrics)
        per_frame_projectile.append(p_metrics)

        ch = str(row.get("character") or "unknown")
        fighter_by_char[ch].append(f_metrics)
        projectile_by_char[ch].append(p_metrics)

    # Aggregate
    agg_f = aggregate_metrics(per_frame_fighter)
    agg_p = aggregate_metrics(per_frame_projectile)

    per_char = {}
    for ch, lst in fighter_by_char.items():
        per_char.setdefault(ch, {})["fighter"] = aggregate_metrics(lst)
    for ch, lst in projectile_by_char.items():
        per_char.setdefault(ch, {})["projectile"] = aggregate_metrics(lst)

    results = {
        "settings": {
            "ann": args.ann,
            "images_root": args.images_root,
            "preds": args.preds,
            "yolo": args.yolo,
            "conf": args.conf,
            "iou": args.iou,
        },
        "summary": {
            "fighter": agg_f,
            "projectile": agg_p,
            "missing_images": missing_images,
            "num_frames": len(ann_rows),
        },
        "per_character": per_char,
    }

    # Write results
    with open(os.path.join(args.outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Per-frame CSV (fighters only + projectile columns)
    csv_path = os.path.join(args.outdir, "per_frame.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame_idx",
                "image",
                "character",
                "f_tp",
                "f_fp",
                "f_fn",
                "f_miou",
                "p_tp",
                "p_fp",
                "p_fn",
                "p_miou",
            ]
        )
        for row, f_m, p_m in zip(ann_rows, per_frame_fighter, per_frame_projectile):
            w.writerow(
                [
                    row.get("frame_index"),
                    row.get("image"),
                    row.get("character"),
                    f_m["tp"],
                    f_m["fp"],
                    f_m["fn"],
                    f"{f_m['miou']:.4f}",
                    p_m["tp"],
                    p_m["fp"],
                    p_m["fn"],
                    f"{p_m['miou']:.4f}",
                ]
            )

    print("Done. Wrote:", os.path.join(args.outdir, "results.json"), "and", csv_path)


if __name__ == "__main__":
    main()
