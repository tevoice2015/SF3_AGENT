# sf3_agent/testing/detection_tracking_evaluation.py
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Callable,
    runtime_checkable,
)

import cv2
import numpy as np

from sf3_agent.domain import Det
from sf3_agent.runtime.main_loop import LoopConfig
from sf3_agent.runtime.tracking import IdentityTracker, hs_hist_from_roi_bgr

BBox = Tuple[int, int, int, int]


# ----------------------------- Conversion utilities -----------------------------


def _xyxy_to_xywh(bb: Tuple[int, int, int, int]) -> BBox:
    x1, y1, x2, y2 = bb
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return (int(x1), int(y1), int(w), int(h))


# ----------------------------- Anotaciones de dataset -----------------------------


@dataclass
class FighterAnnotation:
    identity: str
    bbox: BBox
    label: Optional[str] = None


@dataclass
class ProjectileAnnotation:
    bbox: BBox
    cls: str = "projectile"


@dataclass(init=False)
class FrameAnnotation:
    frame_index: int
    p1_character: str
    p2_character: str
    image_path: Path
    fighters: List[FighterAnnotation]
    projectiles: List["ProjectileAnnotation"] = field(default_factory=list)
    sequence_id: str = "default"
    timestamp: Optional[float] = None

    def __init__(
        self,
        frame_index: int,
        image_path: Path | str,
        fighters: Optional[Sequence[FighterAnnotation]] = None,
        *,
        character: Optional[str] = None,
        p1_character: Optional[str] = None,
        p2_character: Optional[str] = None,
        projectiles: Optional[Sequence["ProjectileAnnotation"]] = None,
        sequence_id: str = "default",
        timestamp: Optional[float] = None,
    ) -> None:
        if character is not None:
            normalized_character = str(character).strip()
            if (
                p1_character is not None
                and str(p1_character).strip() != normalized_character
            ):
                raise ValueError(
                    "FrameAnnotation received conflicting character aliases "
                    "('character' vs 'p1_character')."
                )
            p1_character = normalized_character

        def _norm_char(value: Optional[str], fallback: str) -> str:
            if value is None:
                return fallback
            text = str(value).strip().lower()
            return text or fallback

        fallback_char = "ryu"
        p1_char = _norm_char(p1_character, fallback_char)
        p2_char = _norm_char(p2_character, p1_char)

        self.frame_index = int(frame_index)
        self.image_path = Path(image_path)
        self.fighters = list(fighters or [])
        self.projectiles = list(projectiles or [])
        self.sequence_id = str(sequence_id)
        self.timestamp = float(timestamp) if timestamp is not None else None
        self.p1_character = p1_char
        self.p2_character = p2_char

    @property
    def character(self) -> str:
        """Compat helper: legacy access to main character (P1)."""
        return self.p1_character

    def load_image(self, base_dir: Optional[Path] = None) -> np.ndarray:
        path = self.image_path
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Frame image missing: {path}")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Unable to decode frame image: {path}")
        return frame


class AnnotationDataset:
    """Helper around a directory with annotated frames for evaluation."""

    def __init__(
        self,
        root: Path | str,
        annotation_file: str = "annotations.jsonl",
        character_filter: Optional[str] = None,  # permite filtrar por personaje
    ):
        self.root = Path(root)
        self.annotation_file = self.root / annotation_file
        if not self.annotation_file.exists():
            raise FileNotFoundError(f"Annotation file missing: {self.annotation_file}")
        frames = self._load()
        if character_filter:
            cf = str(character_filter).lower().strip()
            frames = [f for f in frames if f.character.lower() == cf]
        self.frames: List[FrameAnnotation] = frames

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)

    def _load(self) -> List[FrameAnnotation]:
        frames: List[FrameAnnotation] = []
        with self.annotation_file.open("r", encoding="utf-8") as fh:
            if self.annotation_file.suffix == ".jsonl":
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    frames.append(self._parse_record(json.loads(line)))
            else:
                payload = json.load(fh)
                for record in payload:
                    frames.append(self._parse_record(record))
        frames.sort(key=lambda f: (f.sequence_id, f.frame_index, f.timestamp or 0.0))
        return frames

    def _parse_record(self, record: Dict[str, Any]) -> FrameAnnotation:
        fighters: List[FighterAnnotation] = []
        for raw in record.get("fighters", []) or []:
            bbox_raw = raw.get("bbox")
            if bbox_raw is None:
                continue
            bbox = tuple(int(v) for v in bbox_raw)
            label_val = raw.get("label")
            label = str(label_val) if label_val is not None else None
            fighters.append(
                FighterAnnotation(
                    identity=str(raw.get("identity", "")).upper(),
                    bbox=bbox,
                    label=label,
                )
            )
        # Optional projectile annotations
        projectiles: List[ProjectileAnnotation] = []
        for raw in record.get("projectiles", []) or []:
            bbox_raw = raw.get("bbox")
            if bbox_raw is None:
                continue
            bbox = tuple(int(v) for v in bbox_raw)
            cls_val = raw.get("cls")
            cls_s = str(cls_val) if cls_val is not None else "projectile"
            projectiles.append(ProjectileAnnotation(bbox=bbox, cls=cls_s))
        image_val = record.get("image", "")
        image_rel = Path(str(image_val))
        ts_raw = record.get("timestamp")
        try:
            ts_val = float(ts_raw) if ts_raw is not None else None
        except (TypeError, ValueError):
            ts_val = None
        p1_raw = record.get("P1character") or record.get("character") or "ryu"
        p2_raw = record.get("P2character") or p1_raw
        p1_char = str(p1_raw).strip().lower() or "ryu"
        p2_char = str(p2_raw).strip().lower() or "ryu"
        return FrameAnnotation(
            frame_index=int(record.get("frame_index", 0)),
            p1_character=p1_char,
            p2_character=p2_char,
            image_path=image_rel,
            fighters=fighters,
            projectiles=projectiles,
            sequence_id=str(record.get("sequence_id", "default")),
            timestamp=ts_val,
        )

    def iter_frames(self) -> Iterable[FrameAnnotation]:
        return iter(self.frames)


# ---------------------------------- Métricas ------------------------------------


@dataclass
class DetectionMetrics:
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    iou_accum: float = 0.0
    matched: int = 0

    def update(self, tp: int, fp: int, fn: int, iou_sum: float, matches: int) -> None:
        self.true_positives += tp
        self.false_positives += fp
        self.false_negatives += fn
        self.iou_accum += iou_sum
        self.matched += matches

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        if denom == 0:
            return 0.0
        return self.true_positives / denom

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        if denom == 0:
            return 0.0
        return self.true_positives / denom

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if p + r == 0.0:
            return 0.0
        return 2 * p * r / (p + r)

    @property
    def mean_iou(self) -> float:
        if self.matched == 0:
            return 0.0
        return self.iou_accum / self.matched

    @property
    def total(self) -> int:
        """Total de casos con etiqueta (GT): TP + FN."""
        return self.true_positives + self.false_negatives

    def merge(self, other: "DetectionMetrics") -> None:
        self.update(
            other.true_positives,
            other.false_positives,
            other.false_negatives,
            other.iou_accum,
            other.matched,
        )


@dataclass
class IdentityMetrics:
    correct: int = 0
    total: int = 0
    swaps: int = 0
    misses: int = 0

    def update(self, correct: int, total: int, swaps: int, misses: int) -> None:
        self.correct += correct
        self.total += total
        self.swaps += swaps
        self.misses += misses

    @property
    def accuracy(self) -> float:
        if self.total == 0:
            return 0.0
        return self.correct / self.total

    def merge(self, other: "IdentityMetrics") -> None:
        self.update(other.correct, other.total, other.swaps, other.misses)


@dataclass
class CharacterEvaluation:
    detection: DetectionMetrics = field(default_factory=DetectionMetrics)
    projectile_detection: DetectionMetrics = field(default_factory=DetectionMetrics)
    identity: IdentityMetrics = field(default_factory=IdentityMetrics)

    def merge(self, other: "CharacterEvaluation") -> None:
        self.detection.merge(other.detection)
        self.projectile_detection.merge(other.projectile_detection)  # añadido
        self.identity.merge(other.identity)


@dataclass
class PerFrameRecord:
    frame_index: int
    image: Optional[str]  # ruta o nombre de imagen si está disponible
    gt_fighters: int  # cuántos GT fighters hay en el frame
    det_fighters: int  # cuántos fighters detectó el modelo
    fn_fighters: int  # cuántos GT fighters quedaron sin match (FN)
    fp_fighters: int  # cuántos detections quedaron sin GT (FP)
    mean_iou_matched: Optional[
        float
    ]  # mIoU de los emparejados en este frame (None si no aplica)
    id_miss: bool  # el tracker marcó "miss" este frame
    id_swap: bool  # hubo swap este frame
    p1_character: str = "ryu"
    p2_character: str = "ryu"
    notes: Optional[str] = None  # libre (p.ej. "occlusion"/"blur"/etc.)

    @property
    def character(self) -> Optional[str]:
        """Compatibilidad con registros anteriores."""
        return self.p1_character


@dataclass
class EvaluationResult:
    overall_detection: DetectionMetrics
    overall_projectile_detection: DetectionMetrics
    overall_identity: IdentityMetrics
    by_character: Dict[str, CharacterEvaluation]
    per_frame: List[PerFrameRecord]


# --------------------------- Protocolos / Adapters ------------------------------


@dataclass
class DetectionPrediction:
    bbox: BBox
    confidence: float
    label: str = "fighter"
    cls_id: int = 0


@dataclass
class TrackerPrediction:
    bbox_p1: Optional[BBox]
    bbox_p2: Optional[BBox]
    inited: bool


@runtime_checkable
class DetectorAdapter(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionPrediction]: ...


@runtime_checkable
class TrackerAdapter(Protocol):
    def reset(self) -> None: ...

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[DetectionPrediction],
        frame_index: int,
    ) -> TrackerPrediction: ...


class YOLODetectorAdapter:
    """Thin wrapper so the Ultralytics detector fits the testing protocol."""

    def __init__(self, detector) -> None:
        self.detector = detector

    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionPrediction]:
        try:
            raw = self.detector.detect_all(frame_bgr)
        except AttributeError:
            raw = self.detector.detect(frame_bgr)
        preds: List[DetectionPrediction] = []
        for det in raw:
            if isinstance(det, dict):
                bb = det.get("bb") or det.get("bbox")
                if bb is None:
                    continue
                preds.append(
                    DetectionPrediction(
                        bbox=tuple(int(v) for v in bb),
                        confidence=float(det.get("conf", 0.0)),
                        label=str(det.get("cls", "fighter")),
                        cls_id=int(det.get("cls_id", 0)),
                    )
                )
            else:
                if len(det) >= 2:
                    bb = tuple(int(v) for v in det[0])
                    conf = float(det[1])
                    cls_id = int(det[2]) if len(det) >= 3 else 0
                    preds.append(
                        DetectionPrediction(
                            bbox=bb,
                            confidence=conf,
                            label="fighter" if cls_id == 0 else str(cls_id),
                            cls_id=cls_id,
                        )
                    )
        return preds


class IdentityTrackerAdapter:
    """Adapter that exposes IdentityTracker through TrackerAdapter protocol."""

    def __init__(self, loop_config: LoopConfig, i_am_p1: bool = True) -> None:
        self.loop_config = loop_config
        self.i_am_p1 = bool(i_am_p1)
        self._tracker = self._make_tracker()

    def _make_tracker(self) -> IdentityTracker:
        tracker = IdentityTracker()
        tracker.set_perspective(self.i_am_p1)
        return tracker

    def reset(self) -> None:
        self._tracker = self._make_tracker()

    def _crop(
        self, frame_bgr: np.ndarray, rect: Tuple[int, int, int, int]
    ) -> np.ndarray:
        x1, y1, x2, y2 = rect
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame_bgr.shape[1], x2)
        y2 = min(frame_bgr.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=frame_bgr.dtype)
        return frame_bgr[y1:y2, x1:x2]

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[DetectionPrediction],
        frame_index: int,
    ) -> TrackerPrediction:
        domain_dets: List[Det] = []
        for idx, det in enumerate(detections):
            x, y, w, h = det.bbox
            xyxy = (x, y, x + w, y + h)
            label = det.label.lower() if det.label else ""
            cls = "projectile" if "projectile" in label else "fighter"
            domain_dets.append(
                Det(
                    id=None,
                    cls=cls,
                    xyxy=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                    conf=float(det.confidence),
                )
            )
        roi_p1 = self._crop(frame_bgr, self.loop_config.portrait_p1)
        roi_p2 = self._crop(frame_bgr, self.loop_config.portrait_p2)
        face_p1 = hs_hist_from_roi_bgr(roi_p1)
        face_p2 = hs_hist_from_roi_bgr(roi_p2)
        self._tracker.set_frame(frame_bgr)
        self._tracker.set_face_histograms(face_p1, face_p2)
        snapshot = self._tracker.step(frame_index, domain_dets)

        bbox_p1 = None
        bbox_p2 = None
        for track in snapshot.tracks:
            if track.cls == "p1":
                bbox_p1 = _xyxy_to_xywh(track.xyxy)
            elif track.cls == "p2":
                bbox_p2 = _xyxy_to_xywh(track.xyxy)

        return TrackerPrediction(
            bbox_p1=bbox_p1,
            bbox_p2=bbox_p2,
            inited=bool(self._tracker.inited),
        )


# ------------------------------ Motor de evaluación -----------------------------


class EvaluationEngine:
    """Coordinates detector/tracker evaluation against an annotated dataset."""

    def __init__(
        self,
        dataset: Iterable[FrameAnnotation] | AnnotationDataset,
        detector: DetectorAdapter,
        tracker: TrackerAdapter,
        loop_config: LoopConfig,  # posicional
        iou_threshold: float = 0.5,
    ) -> None:
        if isinstance(dataset, AnnotationDataset):
            self.dataset = list(dataset.iter_frames())
            self.base_dir = dataset.root
        else:
            self.dataset = list(dataset)
            self.base_dir = None
        self.detector = detector
        self.tracker = tracker
        self.loop_config = loop_config
        self.iou_threshold = float(iou_threshold)

    def run(self) -> EvaluationResult:
        overall_det = DetectionMetrics()
        overall_proj = DetectionMetrics()
        overall_id = IdentityMetrics()
        per_char: Dict[str, CharacterEvaluation] = defaultdict(CharacterEvaluation)
        per_frame_records: List[PerFrameRecord] = []

        current_sequence: Optional[str] = None
        for frame in self.dataset:
            if frame.sequence_id != current_sequence:
                self.tracker.reset()
                current_sequence = frame.sequence_id

            image = frame.load_image(base_dir=self.base_dir)
            det_preds = self.detector.detect(image)

            # --- Fighters detection (scoring + per-frame breakdown)
            gt_fighters = [ann.bbox for ann in frame.fighters]
            pred_fighter_boxes = [
                pred.bbox for pred in det_preds if self._is_pred_fighter(pred)
            ]
            matched, iou_sum, unmatched_gt, unmatched_pred = self._match_pairs(
                pred_fighter_boxes, gt_fighters
            )
            det_f = DetectionMetrics()
            det_f.update(
                tp=matched,
                fp=len(unmatched_pred),
                fn=len(unmatched_gt),
                iou_sum=iou_sum,
                matches=matched,
            )
            overall_det.merge(det_f)
            per_char[frame.p1_character].detection.merge(det_f)

            # --- Projectiles detection (solo si hay GT de proyectiles en el frame)
            if frame.projectiles:
                gt_proj = [ann.bbox for ann in frame.projectiles]
                pred_proj_boxes = [
                    pred.bbox for pred in det_preds if self._is_pred_projectile(pred)
                ]
                m_p, iou_p, un_gt_p, un_pr_p = self._match_pairs(
                    pred_proj_boxes, gt_proj
                )
                det_p = DetectionMetrics()
                det_p.update(
                    tp=m_p,
                    fp=len(un_pr_p),
                    fn=len(un_gt_p),
                    iou_sum=iou_p,
                    matches=m_p,
                )
                overall_proj.merge(det_p)
                per_char[frame.p1_character].projectile_detection.merge(det_p)

            # --- Tracker / identity
            tracker_pred = self.tracker.update(image, det_preds, frame.frame_index)
            id_metrics = self._score_identities(tracker_pred, frame.fighters)
            overall_id.merge(id_metrics)
            per_char[frame.p1_character].identity.merge(id_metrics)

            # --- Per-frame record
            mean_iou = (iou_sum / matched) if matched > 0 else None
            img_path = (
                frame.image_path
                if frame.image_path.is_absolute()
                else (
                    (self.base_dir / frame.image_path).resolve()
                    if self.base_dir
                    else frame.image_path
                )
            )
            per_frame_records.append(
                PerFrameRecord(
                    frame_index=frame.frame_index,
                    image=str(img_path),
                    gt_fighters=len(gt_fighters),
                    det_fighters=len(pred_fighter_boxes),
                    fn_fighters=len(unmatched_gt),
                    fp_fighters=len(unmatched_pred),
                    mean_iou_matched=mean_iou,
                    id_miss=(id_metrics.misses > 0),
                    id_swap=(id_metrics.swaps > 0),
                    p1_character=frame.p1_character,
                    p2_character=frame.p2_character,
                    notes=None,
                )
            )

        return EvaluationResult(
            overall_detection=overall_det,
            overall_projectile_detection=overall_proj,
            overall_identity=overall_id,
            by_character=dict(per_char),
            per_frame=per_frame_records,
        )

    def _score_detections(
        self,
        predictions: Sequence[DetectionPrediction],
        gt_boxes: Sequence[BBox],
        *,
        pred_filter: Optional[Callable[[DetectionPrediction], bool]] = None,
    ) -> DetectionMetrics:
        if pred_filter is None:
            pred_filter = self._is_pred_fighter
        pred_boxes = [pred.bbox for pred in predictions if pred_filter(pred)]
        matched, iou_sum, unmatched_gt, unmatched_pred = self._match_pairs(
            pred_boxes, gt_boxes
        )

        metrics = DetectionMetrics()
        metrics.update(
            tp=matched,
            fp=len(unmatched_pred),
            fn=len(unmatched_gt),
            iou_sum=iou_sum,
            matches=matched,
        )
        return metrics

    def _match_pairs(
        self,
        pred_boxes: Sequence[BBox],
        gt_boxes: Sequence[BBox],
    ) -> Tuple[int, float, List[int], List[int]]:
        """
        Empareja pred_boxes con gt_boxes por IoU >= threshold.
        Devuelve:
          matched: cantidad de matches
          iou_sum: suma de IoUs de los matched
          unmatched_gt: índices de GT sin match
          unmatched_pred: índices de pred sin match
        """
        pairs: List[Tuple[float, int, int]] = []
        for i, pred in enumerate(pred_boxes):
            for j, gt in enumerate(gt_boxes):
                iou = self._iou(pred, gt)
                if iou >= self.iou_threshold:
                    pairs.append((iou, i, j))
        pairs.sort(reverse=True)

        used_preds: set[int] = set()
        used_gt: set[int] = set()
        matched = 0
        iou_sum = 0.0
        for iou, i_idx, j_idx in pairs:
            if i_idx in used_preds or j_idx in used_gt:
                continue
            used_preds.add(i_idx)
            used_gt.add(j_idx)
            matched += 1
            iou_sum += iou

        unmatched_gt = [j for j in range(len(gt_boxes)) if j not in used_gt]
        unmatched_pred = [i for i in range(len(pred_boxes)) if i not in used_preds]
        return matched, iou_sum, unmatched_gt, unmatched_pred

    @staticmethod
    def _is_pred_fighter(pred: DetectionPrediction) -> bool:
        try:
            return pred.cls_id in (0, -1) or str(pred.label).lower() == "fighter"
        except Exception:
            return False

    @staticmethod
    def _is_pred_projectile(pred: DetectionPrediction) -> bool:
        try:
            return str(pred.label).lower() == "projectile"
        except Exception:
            return False

    def _score_identities(
        self,
        prediction: TrackerPrediction,
        fighters: Sequence[FighterAnnotation],
    ) -> IdentityMetrics:
        metrics = IdentityMetrics()
        if not fighters:
            return metrics
        gt_map = {ann.identity.upper(): ann.bbox for ann in fighters}
        gt_p1 = gt_map.get("P1")
        gt_p2 = gt_map.get("P2")
        total = int(gt_p1 is not None) + int(gt_p2 is not None)
        correct = 0
        swaps = 0
        misses = 0

        if gt_p1 is not None:
            if prediction.bbox_p1 is None:
                misses += 1
            else:
                iou_p1 = self._iou(prediction.bbox_p1, gt_p1)
                if iou_p1 >= self.iou_threshold:
                    correct += 1
                elif (
                    gt_p2 is not None
                    and self._iou(prediction.bbox_p1, gt_p2) >= self.iou_threshold
                ):
                    swaps += 1
        if gt_p2 is not None:
            if prediction.bbox_p2 is None:
                misses += 1
            else:
                iou_p2 = self._iou(prediction.bbox_p2, gt_p2)
                if iou_p2 >= self.iou_threshold:
                    correct += 1
                elif (
                    gt_p1 is not None
                    and self._iou(prediction.bbox_p2, gt_p1) >= self.iou_threshold
                ):
                    swaps += 1
        metrics.update(correct, total, swaps, misses)
        return metrics

    @staticmethod
    def _iou(a: BBox, b: BBox) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        a_x2 = ax + aw
        a_y2 = ay + ah
        b_x2 = bx + bw
        b_y2 = by + bh
        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(a_x2, b_x2)
        y2 = min(a_y2, b_y2)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / union
