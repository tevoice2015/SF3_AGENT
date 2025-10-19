# runtime/tracker.py
"""
Anchor-based identity tracking for SFIII: 3rd Strike.

This module implements a minimal, fast, mirror-safe player identity system that:

- Collects 4–6 clean early-frame samples to build fixed color/shape anchors.
- Uses the IAM/seed perspective only during anchoring to label self vs opponent.
- Scores per-frame hypotheses (keep vs swap) against the frozen anchors.
- Applies gap-based acceptance, IOU freeze guards, uncertainty/contradictory streaks,
  hysteresis-driven recovery, and swap cooldowns.
- Exposes lightweight telemetry through ``IdentityTracker.last_trace``.

Public API (kept for backward compatibility):
  - hs_hist_from_roi_bgr(roi_bgr) -> np.ndarray | None
  - IdentityTracker.set_perspective(i_am_p1: bool) -> None
  - IdentityTracker.ready_for_policy() -> bool
  - IdentityTracker.reset() -> None
  - IdentityTracker.update(frame_bgr, dets, face_p1_hist, face_p2_hist)
      -> (bb_p1, bb_p2, inited)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import os
import time
import math

# ---------------------------------------------------------------------------
# Debug helper (optional project logger)
# ---------------------------------------------------------------------------
try:  # pragma: no cover - debug helper availability is env-dependent
    from sf3_agent import dbg  # type: ignore
except Exception:  # pragma: no cover

    class _Dbg:
        def info(self, *a, **k):  # noqa: D401 - no doc comment needed
            pass

        def warn(self, *a, **k):
            pass

        def error(self, *a, **k):
            pass

        def debug(self, *a, **k):
            pass

        def cat(self, *a, **k):
            return self

        def log(self, *a, **k):
            pass

    dbg = _Dbg()  # type: ignore


# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityTrackerConfig:
    anchor_samples_min: int = 4
    anchor_samples_max: int = 6
    anchor_max_iou: float = 0.25
    anchor_min_conf: float = 0.40
    # Fast path swap when H1 dominates H0 strongly (post-anchors):
    anchor_force_swap_margin: float = 0.35
    # Pre-swap during evaluation based on body anchors (not portraits):
    anchor_pre_swap_margin: float = 0.35

    gamma_decision: float = 0.08
    gamma_recover: float = 0.14
    gamma_revert: float = 0.20
    iou_freeze: float = 0.40
    iou_freeze_hard: float = 0.50
    reanchor_trigger_frames: int = 8
    cooldown_seconds: float = 0.75
    recent_switch_window: float = 1.6
    color_part_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    mix_color_weight: float = 0.7
    mix_shape_weight: float = 0.3
    lock_after_stable_frames: int = 6
    sat_thresh: int = 35
    val_thresh: int = 32
    hist_bins: int = 12
    allow_missing_parts: bool = True

    @classmethod
    def from_env(cls) -> "IdentityTrackerConfig":
        def _float(name: str, default: float) -> float:
            try:
                return float(os.environ.get(name, default))
            except Exception:
                return default

        def _int(name: str, default: int) -> int:
            try:
                return int(os.environ.get(name, default))
            except Exception:
                return default

        return cls(
            gamma_decision=_float("SF3_ID_GAMMA_DECISION", cls.gamma_decision),
            gamma_recover=_float("SF3_ID_GAMMA_RECOVER", cls.gamma_recover),
            gamma_revert=_float("SF3_ID_GAMMA_REVERT", cls.gamma_revert),
            iou_freeze=_float("SF3_ID_IOU_FREEZE", cls.iou_freeze),
            iou_freeze_hard=_float("SF3_ID_IOU_FREEZE_CRIT", cls.iou_freeze_hard),
            reanchor_trigger_frames=_int(
                "SF3_ID_REANCHOR_FRAMES", cls.reanchor_trigger_frames
            ),
            cooldown_seconds=_float("SF3_ID_COOLDOWN", cls.cooldown_seconds),
            recent_switch_window=_float(
                "SF3_ID_RECENT_WINDOW", cls.recent_switch_window
            ),
            lock_after_stable_frames=_int(
                "SF3_ID_LOCK_STABLE_FRAMES", cls.lock_after_stable_frames
            ),
            sat_thresh=_int("SF3_ID_SAT_THRESH", cls.sat_thresh),
            val_thresh=_int("SF3_ID_VAL_THRESH", cls.val_thresh),
            hist_bins=_int("SF3_ID_HIST_BINS", cls.hist_bins),
            anchor_samples_min=_int("SF3_ID_ANCHOR_MIN", cls.anchor_samples_min),
            anchor_samples_max=_int("SF3_ID_ANCHOR_MAX", cls.anchor_samples_max),
            anchor_force_swap_margin=_float(
                "SF3_ID_ANCHOR_FORCE_SWAP", cls.anchor_force_swap_margin
            ),
            anchor_pre_swap_margin=_float(
                "SF3_ID_ANCHOR_PRE_SWAP", cls.anchor_pre_swap_margin
            ),
        )


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class SampleFeature:
    torso_hist: Optional[np.ndarray]
    torso_sv: Optional[np.ndarray]
    torso_mean: Optional[np.ndarray]
    pants_hist: Optional[np.ndarray]
    pants_sv: Optional[np.ndarray]
    pants_mean: Optional[np.ndarray]
    fine_hist: Optional[np.ndarray]
    fine_sv: Optional[np.ndarray]
    fine_mean: Optional[np.ndarray]
    shape: Optional[np.ndarray]


@dataclass
class Anchor:
    torso_hist: Optional[np.ndarray]
    torso_sv: Optional[np.ndarray]
    torso_mean: Optional[np.ndarray]
    pants_hist: Optional[np.ndarray]
    pants_sv: Optional[np.ndarray]
    pants_mean: Optional[np.ndarray]
    fine_hist: Optional[np.ndarray]
    fine_sv: Optional[np.ndarray]
    fine_mean: Optional[np.ndarray]
    shape: np.ndarray


@dataclass(frozen=True)
class NormalizedDetection:
    bb: Tuple[int, int, int, int]
    conf: float
    center: Tuple[float, float]


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _clip_bb(
    bb: Sequence[float],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x, y, w, h = bb
    x = int(round(max(0.0, min(x, width - 1))))
    y = int(round(max(0.0, min(y, height - 1))))
    w = int(round(max(1.0, min(w, width - x))))
    h = int(round(max(1.0, min(h, height - y))))
    return (x, y, w, h)


def _bb_iou(
    a: Optional[Tuple[int, int, int, int]],
    b: Optional[Tuple[int, int, int, int]],
) -> float:
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def _center(bb: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = bb
    return (x + w / 2.0, y + h / 2.0)


def _sq_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _shape_vector(bb: Tuple[int, int, int, int]) -> np.ndarray:
    _, _, w, h = bb
    h = max(1, h)
    w = max(1, w)
    aspect = w / float(h)
    aspect_norm = np.clip((aspect - 0.3) / (3.2 - 0.3), 0.0, 1.0)
    area = float(w * h)
    perimeter = float(2 * (w + h))
    compact = (
        4.0 * math.pi * area / (perimeter * perimeter + 1e-6) if perimeter > 0 else 0.0
    )
    compact_norm = np.clip(compact, 0.0, 1.0)
    return np.array([aspect_norm, compact_norm], dtype=np.float32)


PART_SPECS: Dict[str, Tuple[float, float, float, float]] = {
    "torso": (0.20, 0.80, 0.18, 0.60),
    "pants": (0.25, 0.75, 0.55, 0.96),
    "fine": (0.12, 0.88, 0.00, 0.26),
}


def _crop_part(
    frame_bgr: np.ndarray,
    bb: Tuple[int, int, int, int],
    part: str,
) -> Optional[np.ndarray]:
    if part not in PART_SPECS:
        return None
    x, y, w, h = bb
    fx0, fx1, fy0, fy1 = PART_SPECS[part]
    x0 = int(round(x + fx0 * w))
    x1 = int(round(x + fx1 * w))
    y0 = int(round(y + fy0 * h))
    y1 = int(round(y + fy1 * h))
    h_tot, w_tot = frame_bgr.shape[:2]
    x0 = max(0, min(x0, w_tot - 1))
    x1 = max(0, min(x1, w_tot))
    y0 = max(0, min(y0, h_tot - 1))
    y1 = max(0, min(y1, h_tot))
    if x1 <= x0 or y1 <= y0:
        return None
    return frame_bgr[y0:y1, x0:x1]


def _hist_from_roi(
    roi_bgr: np.ndarray,
    *,
    bins: int,
    sat_thresh: int,
    val_thresh: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = (s >= sat_thresh) & (v >= val_thresh)
    mask_u8 = (mask.astype(np.uint8)) * 255
    hist = cv2.calcHist([hsv], [0], mask_u8, [bins], [0, 180])
    hist = hist.astype(np.float32).reshape(-1)
    total = float(hist.sum())
    if total <= 1e-6:
        hist = np.full((bins,), 1.0 / bins, dtype=np.float32)
    else:
        hist /= total
    if mask.any():
        s_mean = float(s[mask].mean()) / 255.0
        v_mean = float(v[mask].mean()) / 255.0
        bgr_mean = roi_bgr[mask].mean(axis=0) / 255.0
    else:
        s_mean = float(s.mean()) / 255.0
        v_mean = float(v.mean()) / 255.0
        bgr_mean = roi_bgr.reshape(-1, 3).mean(axis=0) / 255.0
    return (
        hist,
        np.array([s_mean, v_mean], dtype=np.float32),
        np.array(bgr_mean, dtype=np.float32),
    )


def _median_or_none(arrs: Iterable[np.ndarray]) -> Optional[np.ndarray]:
    arrs_list = [np.asarray(a, dtype=np.float32) for a in arrs]
    if not arrs_list:
        return None
    stacked = np.stack(arrs_list, axis=0)
    return np.median(stacked, axis=0).astype(np.float32)


def _color_similarity(
    anchor_hist: Optional[np.ndarray],
    anchor_sv: Optional[np.ndarray],
    anchor_mean: Optional[np.ndarray],
    cand_hist: Optional[np.ndarray],
    cand_sv: Optional[np.ndarray],
    cand_mean: Optional[np.ndarray],
) -> float:
    components: List[Tuple[float, float]] = []
    if anchor_hist is not None and cand_hist is not None:
        hist_sim = 1.0 - 0.5 * float(np.abs(anchor_hist - cand_hist).sum())
        components.append((float(np.clip(hist_sim, 0.0, 1.0)), 0.6))
    if anchor_sv is not None and cand_sv is not None:
        sv_diff = np.abs(anchor_sv - cand_sv).mean()
        sv_sim = float(np.clip(1.0 - sv_diff, 0.0, 1.0))
        components.append((sv_sim, 0.2))
    if anchor_mean is not None and cand_mean is not None:
        mean_diff = float(np.abs(anchor_mean - cand_mean).mean())
        mean_sim = float(np.clip(1.0 - mean_diff, 0.0, 1.0))
        components.append((mean_sim, 0.2))
    if not components:
        return 0.0
    weight_sum = sum(w for _, w in components)
    if weight_sum <= 1e-6:
        return float(np.mean([c for c, _ in components]))
    return float(sum(c * w for c, w in components) / weight_sum)


def _shape_similarity(
    anchor_shape: Optional[np.ndarray],
    cand_shape: Optional[np.ndarray],
) -> float:
    if anchor_shape is None or cand_shape is None:
        return 0.0
    diff = np.abs(anchor_shape - cand_shape).sum()
    return float(np.clip(1.0 - 0.5 * diff, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Public helper preserved from legacy tracker
# ---------------------------------------------------------------------------


def hs_hist_from_roi_bgr(roi_bgr: np.ndarray):
    """Public helper used by tests/pipeline to build portrait histograms."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = (s >= 35) & (v >= 35)
    mask_u8 = mask.astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [24, 24], [0, 180, 0, 256])
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total <= 1e-6:
        return None
    hist /= total
    return hist


# ---------------------------------------------------------------------------
# Identity tracker main class
# ---------------------------------------------------------------------------


class LegacyIdentityTracker:
    def __init__(self, config: Optional[IdentityTrackerConfig] = None) -> None:
        self.cfg = config or IdentityTrackerConfig.from_env()
        self._i_am_p1: bool = True
        self.reset()

    # ------------------------------------------------------------------ State
    def reset(self) -> None:
        self.inited = False
        self.palette_locked = False
        self.bb_p1: Optional[Tuple[int, int, int, int]] = None
        self.bb_p2: Optional[Tuple[int, int, int, int]] = None
        self._anchor_self: Optional[Anchor] = None
        self._anchor_opp: Optional[Anchor] = None
        self._self_samples: List[SampleFeature] = []
        self._opp_samples: List[SampleFeature] = []
        self._frame_counter = 0
        self._uncertain_streak = 0
        self._contradictory_streak = 0
        self._stable_frames = 0
        self._last_self_bb: Optional[Tuple[int, int, int, int]] = None
        self._last_opp_bb: Optional[Tuple[int, int, int, int]] = None
        self._last_scores: Dict[str, float] = {}
        self._last_trace: Dict[str, Any] = {}
        self._last_switch_ts: float = 0.0
        self._cooldown_until: float = 0.0
        self._switch_count: int = 0
        self._last_assignment_valid = False
        self._anchors_ready = False
        self._seed_prefers_left = True

    # ---------------------------------------------------------------- Perspective
    def set_perspective(self, i_am_p1: bool) -> None:
        self._i_am_p1 = bool(i_am_p1)
        self._seed_prefers_left = bool(i_am_p1)

    # ---------------------------------------------------------------- Readiness
    def ready_for_policy(self) -> bool:
        return self.inited and self.palette_locked

    # ---------------------------------------------------------------- Telemetry
    @property
    def last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    # ---------------------------------------------------------------- Internals
    def _normalize_detections(
        self,
        dets: Sequence[Any],
        frame_shape: Tuple[int, int],
    ) -> List[NormalizedDetection]:
        h, w = frame_shape
        out: List[NormalizedDetection] = []
        for det in dets or []:
            if det is None:
                continue
            bb: Optional[Tuple[float, float, float, float]] = None
            conf = 0.0
            label: Optional[str] = None
            cls_id: Optional[int] = None
            if isinstance(det, dict):
                bb = det.get("bb") or det.get("bbox") or det.get("rect")
                conf = float(det.get("conf", 0.0))
                label = str(det.get("cls", "fighter")).lower()
                cls_id = det.get("cls_id", det.get("cls"))
            else:
                if len(det) >= 2:
                    bb = det[0]
                    conf = float(det[1])
                if len(det) >= 3:
                    cls_id = det[2]
            if bb is None:
                continue
            if label and "projectile" in label:
                continue
            if cls_id not in (None, 0, "0", "fighter"):
                try:
                    if int(cls_id) != 0:
                        continue
                except Exception:
                    pass
            if conf < 0.01:
                continue
            if len(bb) >= 4:
                nx, ny, nw, nh = bb[:4]
                if nw <= 1 or nh <= 1:
                    continue
                clipped = _clip_bb((nx, ny, nw, nh), w, h)
                cx, cy = _center(clipped)
                out.append(
                    NormalizedDetection(
                        bb=clipped,
                        conf=conf,
                        center=(cx, cy),
                    )
                )
        out.sort(key=lambda d: d.conf, reverse=True)
        return out[:2]

    def _sample_from_detection(
        self, frame_bgr: np.ndarray, det: NormalizedDetection
    ) -> SampleFeature:
        # Micro-opt: convert/calc once per part using shared helper; fine uses looser thresholds.
        torso_roi = _crop_part(frame_bgr, det.bb, "torso")
        pants_roi = _crop_part(frame_bgr, det.bb, "pants")
        fine_roi = _crop_part(frame_bgr, det.bb, "fine")

        torso_hist = torso_sv = torso_mean = None
        if torso_roi is not None and torso_roi.size:
            torso_hist, torso_sv, torso_mean = _hist_from_roi(
                torso_roi,
                bins=self.cfg.hist_bins,
                sat_thresh=self.cfg.sat_thresh,
                val_thresh=self.cfg.val_thresh,
            )

        pants_hist = pants_sv = pants_mean = None
        if pants_roi is not None and pants_roi.size:
            pants_hist, pants_sv, pants_mean = _hist_from_roi(
                pants_roi,
                bins=self.cfg.hist_bins,
                sat_thresh=self.cfg.sat_thresh,
                val_thresh=self.cfg.val_thresh,
            )

        fine_hist = fine_sv = fine_mean = None
        if fine_roi is not None and fine_roi.size:
            fine_hist, fine_sv, fine_mean = _hist_from_roi(
                fine_roi,
                bins=self.cfg.hist_bins,
                sat_thresh=max(self.cfg.sat_thresh - 5, 8),
                val_thresh=max(self.cfg.val_thresh - 5, 8),
            )

        shape = _shape_vector(det.bb)

        return SampleFeature(
            torso_hist=torso_hist,
            torso_sv=torso_sv,
            torso_mean=torso_mean,
            pants_hist=pants_hist,
            pants_sv=pants_sv,
            pants_mean=pants_mean,
            fine_hist=fine_hist,
            fine_sv=fine_sv,
            fine_mean=fine_mean,
            shape=shape,
        )

    def _build_anchor(self, samples: Sequence[SampleFeature]) -> Anchor:
        torso_hist = _median_or_none(
            s.torso_hist for s in samples if s.torso_hist is not None
        )
        torso_sv = _median_or_none(
            s.torso_sv for s in samples if s.torso_sv is not None
        )
        torso_mean = _median_or_none(
            s.torso_mean for s in samples if s.torso_mean is not None
        )
        pants_hist = _median_or_none(
            s.pants_hist for s in samples if s.pants_hist is not None
        )
        pants_sv = _median_or_none(
            s.pants_sv for s in samples if s.pants_sv is not None
        )
        pants_mean = _median_or_none(
            s.pants_mean for s in samples if s.pants_mean is not None
        )
        fine_hist = _median_or_none(
            s.fine_hist for s in samples if s.fine_hist is not None
        )
        fine_sv = _median_or_none(s.fine_sv for s in samples if s.fine_sv is not None)
        fine_mean = _median_or_none(
            s.fine_mean for s in samples if s.fine_mean is not None
        )
        shape = _median_or_none(s.shape for s in samples if s.shape is not None)
        if shape is None:
            shape = np.array([0.5, 0.5], dtype=np.float32)
        return Anchor(
            torso_hist=torso_hist,
            torso_sv=torso_sv,
            torso_mean=torso_mean,
            pants_hist=pants_hist,
            pants_sv=pants_sv,
            pants_mean=pants_mean,
            fine_hist=fine_hist,
            fine_sv=fine_sv,
            fine_mean=fine_mean,
            shape=shape,
        )

    def _score_candidate(self, anchor: Anchor, sample: SampleFeature) -> float:
        weights = list(self.cfg.color_part_weights)
        parts_available = []
        torso_sim = _color_similarity(
            anchor.torso_hist,
            anchor.torso_sv,
            anchor.torso_mean,
            sample.torso_hist,
            sample.torso_sv,
            sample.torso_mean,
        )
        parts_available.append(torso_sim > 0.0)
        pants_sim = _color_similarity(
            anchor.pants_hist,
            anchor.pants_sv,
            anchor.pants_mean,
            sample.pants_hist,
            sample.pants_sv,
            sample.pants_mean,
        )
        parts_available.append(pants_sim > 0.0)
        fine_sim = _color_similarity(
            anchor.fine_hist,
            anchor.fine_sv,
            anchor.fine_mean,
            sample.fine_hist,
            sample.fine_sv,
            sample.fine_mean,
        )
        parts_available.append(fine_sim > 0.0)
        color_scores = [torso_sim, pants_sim, fine_sim]
        weighted_color = 0.0
        weight_sum = 0.0
        for w, sim, present in zip(weights, color_scores, parts_available):
            if present or not self.cfg.allow_missing_parts:
                weighted_color += w * sim
                weight_sum += (
                    w if present else w * float(not self.cfg.allow_missing_parts)
                )
        if weight_sum > 0:
            color_score = weighted_color / weight_sum
        else:
            color_score = 0.0
        shape_score = _shape_similarity(anchor.shape, sample.shape)
        return float(
            self.cfg.mix_color_weight * color_score
            + self.cfg.mix_shape_weight * shape_score
        )

    def _seed_indices(self, dets: Sequence[NormalizedDetection]) -> Tuple[int, int]:
        if len(dets) < 2:
            raise ValueError("seed requires two detections")
        sorted_idx = sorted(range(len(dets)), key=lambda i: dets[i].center[0])
        if self._seed_prefers_left:
            self_idx = sorted_idx[0]
            opp_idx = sorted_idx[-1]
        else:
            self_idx = sorted_idx[-1]
            opp_idx = sorted_idx[0]
        return self_idx, opp_idx

    def _indices_from_history(
        self, dets: Sequence[NormalizedDetection]
    ) -> Tuple[int, int]:
        if len(dets) < 2:
            raise ValueError("history matching requires two detections")
        if self._last_self_bb is None or self._last_opp_bb is None:
            return self._seed_indices(dets)
        combos = [(0, 1), (1, 0)]
        best = combos[0]
        best_score = -1e9
        for self_idx, opp_idx in combos:
            d_self = dets[self_idx]
            d_opp = dets[opp_idx]
            score = _bb_iou(d_self.bb, self._last_self_bb) + _bb_iou(
                d_opp.bb, self._last_opp_bb
            )
            if score > best_score:
                best_score = score
                best = (self_idx, opp_idx)
        if best_score > 1e-4:
            return best
        # fallback to squared distance if IOU inconclusive
        last_self_center = _center(self._last_self_bb)
        last_opp_center = _center(self._last_opp_bb)
        dist_scores = []
        for self_idx, opp_idx in combos:
            sc = dets[self_idx].center
            oc = dets[opp_idx].center
            score = -_sq_distance(sc, last_self_center) - _sq_distance(
                oc, last_opp_center
            )
            dist_scores.append((score, (self_idx, opp_idx)))
        dist_scores.sort(key=lambda x: x[0], reverse=True)
        return dist_scores[0][1]

    def _set_outputs(
        self,
        self_bb: Optional[Tuple[int, int, int, int]],
        opp_bb: Optional[Tuple[int, int, int, int]],
    ) -> None:
        self._last_self_bb = self_bb
        self._last_opp_bb = opp_bb
        self._last_assignment_valid = self_bb is not None and opp_bb is not None
        if self._i_am_p1:
            self.bb_p1 = self_bb
            self.bb_p2 = opp_bb
        else:
            self.bb_p1 = opp_bb
            self.bb_p2 = self_bb

    # ------------------------------------------------------------------ Update
    def update(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Any],
        face_p1_hist: Any = None,
        face_p2_hist: Any = None,
    ) -> Tuple[
        Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]], bool
    ]:
        # NOTE: face_* args are ignored (legacy signature for compatibility).
        if frame_bgr is None or frame_bgr.size == 0:
            self._last_trace = {"decision": "no_frame"}
            return self.bb_p1, self.bb_p2, self.inited

        self._frame_counter += 1
        now = time.time()  # compute once; reuse everywhere below

        dets = self._normalize_detections(detections, frame_bgr.shape[:2])
        telemetry: Dict[str, Any] = {
            "frame": self._frame_counter,
            "anchors_ready": self._anchors_ready,
            "uncertain_streak": self._uncertain_streak,
            "contradictory_streak": self._contradictory_streak,
            "cooldown_remaining": max(0.0, self._cooldown_until - now),
            # always expose (tests/tools rely on it)
            "switch_count": self._switch_count,
        }

        if len(dets) < 2:
            telemetry.update(
                {
                    "decision": "insufficient",
                    "det_count": len(dets),
                }
            )
            self._uncertain_streak = min(
                self._uncertain_streak + 1, self.cfg.reanchor_trigger_frames
            )
            self._contradictory_streak = 0
            self._stable_frames = 0
            self.palette_locked = (
                self.inited and self._stable_frames >= self.cfg.lock_after_stable_frames
            )
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        pair_iou = _bb_iou(dets[0].bb, dets[1].bb)
        telemetry["pair_iou"] = pair_iou

        if not self._anchors_ready:
            self_idx, opp_idx = self._seed_indices(dets)
            det_self = dets[self_idx]
            det_opp = dets[opp_idx]
            if (
                det_self.conf >= self.cfg.anchor_min_conf
                and det_opp.conf >= self.cfg.anchor_min_conf
                and pair_iou <= self.cfg.anchor_max_iou
            ):
                sample_self = self._sample_from_detection(frame_bgr, det_self)
                sample_opp = self._sample_from_detection(frame_bgr, det_opp)

                self._self_samples.append(sample_self)
                self._opp_samples.append(sample_opp)
                telemetry["anchors_collected"] = (
                    len(self._self_samples),
                    len(self._opp_samples),
                )
                dbg.debug(
                    "id.anchor.collect",
                    samples_me=len(self._self_samples),
                    samples_opp=len(self._opp_samples),
                )
                if len(self._self_samples) > self.cfg.anchor_samples_max:
                    self._self_samples = self._self_samples[
                        -self.cfg.anchor_samples_max :
                    ]
                if len(self._opp_samples) > self.cfg.anchor_samples_max:
                    self._opp_samples = self._opp_samples[
                        -self.cfg.anchor_samples_max :
                    ]
                if (
                    len(self._self_samples) >= self.cfg.anchor_samples_min
                    and len(self._opp_samples) >= self.cfg.anchor_samples_min
                ):
                    self._anchor_self = self._build_anchor(self._self_samples)
                    self._anchor_opp = self._build_anchor(self._opp_samples)
                    self._anchors_ready = True
                    self.inited = True
                    self._stable_frames = 0
                    self._uncertain_streak = 0
                    self._contradictory_streak = 0
                    self._switch_count = 0
                    dbg.info(
                        "id.anchor.ready",
                        samples=len(self._self_samples),
                        mins=self.cfg.anchor_samples_min,
                    )
            telemetry.setdefault("decision", "anchoring")
            self._set_outputs(det_self.bb, det_opp.bb)
            self.palette_locked = False
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        # Anchors ready -------------------------------------------------------
        self_idx, opp_idx = self._indices_from_history(dets)
        det_self = dets[self_idx]
        det_opp = dets[opp_idx]
        if self._anchor_self is None or self._anchor_opp is None:
            dbg.error("id.anchor.missing", ready=self._anchors_ready)
            telemetry["decision"] = "error"
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        anchor_self = self._anchor_self
        anchor_opp = self._anchor_opp

        sample_self = self._sample_from_detection(frame_bgr, det_self)
        sample_opp = self._sample_from_detection(frame_bgr, det_opp)

        score_self_self_initial = self._score_candidate(anchor_self, sample_self)
        score_self_alt_initial = self._score_candidate(anchor_self, sample_opp)
        score_opp_self_initial = self._score_candidate(anchor_opp, sample_self)
        score_opp_opp_initial = self._score_candidate(anchor_opp, sample_opp)
        just_switched = False

        # --- Pre-swap by body anchors (post-anchoring evaluation)
        if (
            score_self_alt_initial - score_self_self_initial
        ) > self.cfg.anchor_pre_swap_margin and (
            score_opp_self_initial - score_opp_opp_initial
        ) > self.cfg.anchor_pre_swap_margin:
            telemetry["anchor_pre_swap"] = True
            self_idx, opp_idx = opp_idx, self_idx
            det_self, det_opp = det_opp, det_self
            sample_self, sample_opp = sample_opp, sample_self
            # Treat as real switch (reuse 'now')
            self._last_switch_ts = now
            self._cooldown_until = now + self.cfg.cooldown_seconds
            self._switch_count += 1
            self._uncertain_streak = 0
            self._contradictory_streak = 0
            self._stable_frames = 1
            telemetry["switch_count"] = self._switch_count
            telemetry["decision"] = "switch"
            # confidence will be set after re-scoring
            just_switched = True

        # Re-score after potential pre-swap
        score_self_self = self._score_candidate(anchor_self, sample_self)
        score_opp_self = self._score_candidate(anchor_opp, sample_self)
        score_self_opp = self._score_candidate(anchor_self, sample_opp)
        score_opp_opp = self._score_candidate(anchor_opp, sample_opp)

        score_h0 = score_self_self + score_opp_opp
        score_h1 = score_self_opp + score_opp_self
        gap = score_h0 - score_h1
        swap_gap = score_h1 - score_h0
        can_instant_swap = (now >= self._cooldown_until) or (
            not self._last_assignment_valid
        )
        if (
            score_h1 > score_h0
            and swap_gap > self.cfg.anchor_force_swap_margin
            and can_instant_swap
        ):
            telemetry["instant_swap"] = True
            self_idx, opp_idx = opp_idx, self_idx
            det_self = dets[self_idx]
            det_opp = dets[opp_idx]
            sample_self, sample_opp = sample_opp, sample_self
            score_self_self = self._score_candidate(anchor_self, sample_self)
            score_opp_self = self._score_candidate(anchor_opp, sample_self)
            score_self_opp = self._score_candidate(anchor_self, sample_opp)
            score_opp_opp = self._score_candidate(anchor_opp, sample_opp)
            score_h0 = score_self_self + score_opp_opp
            score_h1 = score_self_opp + score_opp_self
            gap = score_h0 - score_h1
            swap_gap = score_h1 - score_h0
            self._last_switch_ts = now
            self._cooldown_until = now + self.cfg.cooldown_seconds
            self._switch_count += 1
            self._uncertain_streak = 0
            self._contradictory_streak = 0
            self._stable_frames = 1
            telemetry["switch_count"] = self._switch_count
            # reflect switch this frame
            telemetry["decision"] = "switch"
            telemetry["identity_confidence"] = float(score_h1)
            just_switched = True

        # Telemetry scores and decision shell
        tel = {
            "score_h0": score_h0,
            "score_h1": score_h1,
            "gap_h0": gap,
            "swap_gap": swap_gap,
        }
        if just_switched:
            telemetry["identity_confidence"] = float(max(score_h0, score_h1))
        else:
            tel["decision"] = "pending"
        telemetry.update(tel)
        self._last_scores = {"h0": score_h0, "h1": score_h1}

        # Freeze logic
        freeze = pair_iou >= self.cfg.iou_freeze
        hard_freeze = pair_iou >= self.cfg.iou_freeze_hard
        telemetry["freeze"] = freeze
        already_switched = just_switched or (telemetry.get("decision") == "switch")

        if freeze and self._last_assignment_valid and not already_switched:
            self._set_outputs(det_self.bb, det_opp.bb)
            telemetry["decision"] = "freeze"
            telemetry["identity_confidence"] = score_h0
            self._uncertain_streak = 0
            self._contradictory_streak = 0
            if hard_freeze:
                telemetry["hard_freeze"] = True
            self._stable_frames += 1
            self.palette_locked = (
                self.inited and self._stable_frames >= self.cfg.lock_after_stable_frames
            )
            telemetry["stable_frames"] = self._stable_frames
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        # Keep / Uncertain
        if (gap >= self.cfg.gamma_decision) and not already_switched:
            telemetry["decision"] = "keep"
            telemetry["identity_confidence"] = score_h0
            self._uncertain_streak = 0
            self._contradictory_streak = 0
            self._stable_frames += 1
        elif not already_switched:
            telemetry["decision"] = "uncertain"
            telemetry["identity_confidence"] = max(score_h0, score_h1)
            self._uncertain_streak = min(
                self._uncertain_streak + 1, self.cfg.reanchor_trigger_frames
            )
            if gap <= -self.cfg.gamma_decision:
                self._contradictory_streak = min(
                    self._contradictory_streak + 1,
                    self.cfg.reanchor_trigger_frames,
                )
            else:
                self._contradictory_streak = 0
            self._stable_frames = 0

        telemetry["stable_frames"] = self._stable_frames
        telemetry["uncertain_streak"] = self._uncertain_streak
        telemetry["contradictory_streak"] = self._contradictory_streak

        # Re-anchor trigger
        should_switch = False
        if (
            self._uncertain_streak >= self.cfg.reanchor_trigger_frames
            or self._contradictory_streak >= self.cfg.reanchor_trigger_frames
        ):
            recent_switch = (
                self._last_switch_ts > 0.0
                and (now - self._last_switch_ts) <= self.cfg.recent_switch_window
            )
            threshold = (
                self.cfg.gamma_revert if recent_switch else self.cfg.gamma_recover
            )
            cooldown_active = now < self._cooldown_until and self._last_assignment_valid
            telemetry["reanchor_threshold"] = threshold
            telemetry["cooldown_active"] = cooldown_active
            if swap_gap >= threshold and not cooldown_active:
                should_switch = True

        if should_switch:
            telemetry["decision"] = "switch"
            telemetry["identity_confidence"] = score_h1
            self_idx, opp_idx = opp_idx, self_idx
            det_self = dets[self_idx]
            det_opp = dets[opp_idx]
            self._last_switch_ts = now
            self._cooldown_until = now + self.cfg.cooldown_seconds
            self._switch_count += 1
            self._uncertain_streak = 0
            self._contradictory_streak = 0
            self._stable_frames = 1
            telemetry["switch_count"] = self._switch_count
            dbg.warn(
                "id.reanchor.switch",
                swap_gap=float(swap_gap),
                threshold=float(self.cfg.gamma_recover),
            )

        telemetry["uncertain_streak"] = self._uncertain_streak
        telemetry["contradictory_streak"] = self._contradictory_streak
        telemetry["stable_frames"] = self._stable_frames
        self._set_outputs(det_self.bb, det_opp.bb)
        self.palette_locked = (
            self.inited and self._stable_frames >= self.cfg.lock_after_stable_frames
        )
        telemetry["palette_locked"] = self.palette_locked
        telemetry["time_since_last_switch"] = (
            0.0 if self._last_switch_ts == 0.0 else now - self._last_switch_ts
        )
        # cooldown remaining updated at the end (consistent with any switch this frame)
        telemetry["cooldown_remaining"] = max(0.0, self._cooldown_until - now)
        self._last_trace = telemetry
        return self.bb_p1, self.bb_p2, self.inited


__all__ = ["LegacyIdentityTracker", "hs_hist_from_roi_bgr", "IdentityTrackerConfig"]
