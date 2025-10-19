"""Sampling logic for identity-friendly frames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, MutableMapping, Optional, Tuple

from .config import IdentityConfig

BBox = Tuple[float, float, float, float]
SamplePayload = Dict[str, Any]
SampleRecord = Dict[str, SamplePayload]


def _extract_conf(det: Any) -> Optional[float]:
    if det is None:
        return None
    if isinstance(det, Mapping) and "conf" in det:
        try:
            return float(det["conf"])
        except (TypeError, ValueError):
            return None
    if hasattr(det, "conf"):
        try:
            return float(getattr(det, "conf"))
        except (TypeError, ValueError):
            return None
    return None


def _extract_bbox(det: Any) -> Optional[BBox]:
    candidate = None
    if isinstance(det, Mapping):
        candidate = det.get("bbox") or det.get("bb")
    elif hasattr(det, "bbox"):
        candidate = getattr(det, "bbox")
    elif hasattr(det, "bb"):
        candidate = getattr(det, "bb")
    if candidate is None:
        return None
    if isinstance(candidate, (list, tuple)) and len(candidate) == 4:
        try:
            return tuple(float(v) for v in candidate)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def _extract_parts(det: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(det, Mapping):
        parts = det.get("signature_parts") or det.get("parts")
        if isinstance(parts, Mapping):
            return parts
        return None
    for attr in ("signature_parts", "parts"):
        if hasattr(det, attr):
            parts = getattr(det, attr)
            if isinstance(parts, Mapping):
                return parts
    return None


def _bbox_to_xywh(bbox: BBox) -> Tuple[float, float, float, float]:
    cx, cy, w, h = bbox
    return cx - (w / 2.0), cy - (h / 2.0), w, h


def _bbox_center_y(bbox: BBox) -> float:
    return bbox[1]


def _iou(bbox_a: BBox, bbox_b: BBox) -> float:
    ax, ay, aw, ah = _bbox_to_xywh(bbox_a)
    bx, by, bw, bh = _bbox_to_xywh(bbox_b)
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(aw, 0.0) * max(ah, 0.0)
    area_b = max(bw, 0.0) * max(bh, 0.0)
    denom = area_a + area_b - inter_area
    if denom <= 0.0:
        return 0.0
    return inter_area / denom


@dataclass(slots=True)
class GoodFrameSampler:
    """Collects frame pairs that are stable enough for identity analysis."""

    config: IdentityConfig
    _samples: list[SampleRecord] = None  # type: ignore[assignment]
    _last_center_y: MutableMapping[str, Optional[float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._samples = []
        self._last_center_y = {"p1": None, "p2": None}

    def reset(self) -> None:
        """Clear accumulated samples and state."""
        self._samples.clear()
        self._last_center_y["p1"] = None
        self._last_center_y["p2"] = None

    @property
    def samples(self) -> Tuple[SampleRecord, ...]:
        return tuple(self._samples)

    def enough(self) -> bool:
        return len(self._samples) >= self.config.anchor_min_samples

    def full(self) -> bool:
        return len(self._samples) >= self.config.anchor_max_samples

    def consider(
        self, det_p1: Any, det_p2: Any, frame_width: float, frame_height: float
    ) -> bool:
        """Try to add a new frame pair, returning True if accepted."""
        if self.full():
            return False

        conf_p1 = _extract_conf(det_p1)
        conf_p2 = _extract_conf(det_p2)
        if conf_p1 is None or conf_p2 is None:
            return False
        if (
            conf_p1 < self.config.anchor_min_conf
            or conf_p2 < self.config.anchor_min_conf
        ):
            return False

        bbox_p1 = _extract_bbox(det_p1)
        bbox_p2 = _extract_bbox(det_p2)
        if bbox_p1 is None or bbox_p2 is None:
            return False

        if _iou(bbox_p1, bbox_p2) > self.config.anchor_max_iou:
            return False

        threshold = self.config.jump_thresh * math.hypot(frame_width, frame_height)

        center_p1 = _bbox_center_y(bbox_p1)
        center_p2 = _bbox_center_y(bbox_p2)

        last_p1 = self._last_center_y["p1"]
        last_p2 = self._last_center_y["p2"]
        if last_p1 is not None and abs(center_p1 - last_p1) > threshold:
            return False
        if last_p2 is not None and abs(center_p2 - last_p2) > threshold:
            return False

        sample: SampleRecord = {
            "p1": {
                "detection": det_p1,
                "conf": conf_p1,
                "bbox": bbox_p1,
                "parts": _extract_parts(det_p1),
            },
            "p2": {
                "detection": det_p2,
                "conf": conf_p2,
                "bbox": bbox_p2,
                "parts": _extract_parts(det_p2),
            },
        }
        self._samples.append(sample)
        self._last_center_y["p1"] = center_p1
        self._last_center_y["p2"] = center_p2
        return True
