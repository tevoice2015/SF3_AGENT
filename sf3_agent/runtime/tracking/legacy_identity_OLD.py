"""
Modernised legacy identity tracker with composite association cost and
telemetry suitable for overlays.

Public API preserved:
  - hs_hist_from_roi_bgr
  - IdentityTrackerConfig
  - LegacyIdentityTracker
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import os

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Debug helper (optional)
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - debug helper availability is env-dependent
    from sf3_agent import dbg  # type: ignore
except Exception:  # pragma: no cover

    class _Dbg:
        def info(self, *a, **k):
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


# --------------------------------------------------------------------------- #
# Utility helpers
# --------------------------------------------------------------------------- #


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
    if not a or not b:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    a_x2, a_y2 = ax + aw, ay + ah
    b_x2, b_y2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(a_x2, b_x2)
    inter_y2 = min(a_y2, b_y2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = aw * ah
    area_b = bw * bh
    denom = area_a + area_b - inter
    if denom <= 0:
        return 0.0
    return float(inter / denom)


def _center(bb: Optional[Tuple[int, int, int, int]]) -> Tuple[float, float]:
    if not bb:
        return (0.0, 0.0)
    x, y, w, h = bb
    return (x + w / 2.0, y + h / 2.0)


def _hue_hist(segment: np.ndarray, bins: int) -> Optional[np.ndarray]:
    if segment.size == 0:
        return None
    hsv = cv2.cvtColor(segment, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).astype(np.float32).flatten()
    total = hist.sum()
    if total <= 1e-6:
        return None
    hist /= float(total)
    s_mean = float(hsv[:, :, 1].mean() / 255.0)
    v_mean = float(hsv[:, :, 2].mean() / 255.0)
    return np.concatenate([hist, np.array([s_mean, v_mean], dtype=np.float32)])


def _color_vector(
    frame: np.ndarray,
    bb: Tuple[int, int, int, int],
    bins: int,
) -> Optional[np.ndarray]:
    x, y, w, h = bb
    roi = frame[y : y + h, x : x + w]
    if roi.size == 0:
        return None
    thirds = max(1, h // 3)
    segments = [
        roi[0:thirds, :, :],  # head/fine
        roi[thirds : min(2 * thirds, h), :, :],  # torso
        roi[min(2 * thirds, h) : h, :, :],  # pants
    ]
    vectors: List[np.ndarray] = []
    for seg in segments:
        vec = _hue_hist(seg, bins)
        if vec is None:
            return None
        vectors.append(vec)
    return np.concatenate(vectors).astype(np.float32)


def _color_distance(vec: Optional[np.ndarray], seed: Optional[np.ndarray]) -> float:
    if vec is None or seed is None:
        return float("inf")
    diff = vec - seed
    return float(np.linalg.norm(diff))


def hs_hist_from_roi_bgr(roi_bgr: np.ndarray, bins: int = 16) -> Optional[np.ndarray]:
    """Backward compatible helper for tests/tools."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).astype(np.float32).flatten()
    total = hist.sum()
    if total <= 1e-6:
        return None
    hist /= float(total)
    return hist


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IdentityTrackerConfig:
    """Tunable knobs for the Hungarian based identity tracker."""

    assoc_alpha: float = 0.55
    assoc_beta: float = 0.35
    assoc_gamma: float = 0.10
    freeze_iou: float = 0.65
    freeze_frames: int = 6
    cooldown_frames: int = 12
    flip_guard_frames: int = 8
    ema_tau: float = 12.0
    hist_bins: int = 16
    ttl_frames: int = 90
    round_start_grace: int = 18
    seed_bias: float = 0.28  # how strongly we pull towards the spawn side
    min_confidence: float = 0.35
    anchor_samples_min: int = 4
    anchor_samples_max: int = 6
    anchor_min_conf: float = 0.35
    anchor_max_iou: float = 0.30
    color_part_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    id_w_color: float = 0.7
    id_w_shape: float = 0.3
    strict_policy: str = "infinite"
    seed_check_interval_frames: int = 30
    seed_margin: float = 0.15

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
            assoc_alpha=_float("SF3_ID_ASSOC_ALPHA", cls.assoc_alpha),
            assoc_beta=_float("SF3_ID_ASSOC_BETA", cls.assoc_beta),
            assoc_gamma=_float("SF3_ID_ASSOC_GAMMA", cls.assoc_gamma),
            freeze_iou=_float("SF3_ID_FREEZE_IOU", cls.freeze_iou),
            freeze_frames=_int("SF3_ID_FREEZE_FRAMES", cls.freeze_frames),
            cooldown_frames=_int("SF3_ID_COOLDOWN_FRAMES", cls.cooldown_frames),
            flip_guard_frames=_int("SF3_ID_FLIP_GUARD_FRAMES", cls.flip_guard_frames),
            ema_tau=_float("SF3_ID_EMA_TAU", cls.ema_tau),
            hist_bins=_int("SF3_ID_HIST_BINS", cls.hist_bins),
            ttl_frames=_int("SF3_ID_TTL_FRAMES", cls.ttl_frames),
            round_start_grace=_int("SF3_ID_ROUND_GRACE_FRAMES", cls.round_start_grace),
            seed_bias=_float("SF3_ID_SEED_BIAS", cls.seed_bias),
            min_confidence=_float("SF3_ID_MIN_CONF", cls.min_confidence),
            anchor_samples_min=_int("SF3_ID_ANCHOR_MIN", cls.anchor_samples_min),
            anchor_samples_max=_int("SF3_ID_ANCHOR_MAX", cls.anchor_samples_max),
            anchor_min_conf=_float("SF3_ID_ANCHOR_MIN_CONF", cls.anchor_min_conf),
            anchor_max_iou=_float("SF3_ID_ANCHOR_MAX_IOU", cls.anchor_max_iou),
            seed_check_interval_frames=_int(
                "SF3_ID_SEED_CHECK_FRAMES", cls.seed_check_interval_frames
            ),
            seed_margin=_float("SF3_ID_SEED_MARGIN", cls.seed_margin),
        )


@dataclass
class NormalizedDetection:
    bb: Tuple[int, int, int, int]
    conf: float
    center: Tuple[float, float]
    color_vec: Optional[np.ndarray]
    index: int


# --------------------------------------------------------------------------- #
# Legacy identity tracker with Hungarian association
# --------------------------------------------------------------------------- #


class LegacyIdentityTracker:
    cfg: IdentityTrackerConfig

    def __init__(self, config: Optional[IdentityTrackerConfig] = None) -> None:
        self.cfg = config or IdentityTrackerConfig()
        self._i_am_p1 = True
        self.reset()

    # ------------------------------------------------------------------ API helpers
    def reset(self) -> None:
        self.bb_p1: Optional[Tuple[int, int, int, int]] = None
        self.bb_p2: Optional[Tuple[int, int, int, int]] = None
        self.inited = False
        self.palette_locked = False
        self._frame_width = 384
        self._frame_height = 224
        self._frame_index = 0
        self._round_grace_remaining = self.cfg.round_start_grace
        self._cooldown_frames_remaining = 0
        self._freeze_frames_remaining = 0
        self._flip_guard_counter = 0
        self._swap_guard_blocks = 0
        self._last_assignment: Dict[str, Optional[int]] = {"self": None, "opp": None}
        self._last_bb: Dict[str, Optional[Tuple[int, int, int, int]]] = {
            "self": None,
            "opp": None,
        }
        self._ema: Dict[str, Optional[np.ndarray]] = {"self": None, "opp": None}
        self._ema_last_seen: Dict[str, int] = {"self": 0, "opp": 0}
        self._side_seed = {"self": 0.28, "opp": 0.72}
        self._seed_color: Dict[str, Optional[np.ndarray]] = {
            "self": None,
            "opp": None,
        }
        self._seed_check_interval_frames = max(
            1, int(self.cfg.seed_check_interval_frames)
        )
        self._seed_margin = float(self.cfg.seed_margin)
        self._last_seed_check_frame = 0
        self._stable_frames = 0
        self._last_trace: Dict[str, Any] = {"decision": "reset"}
        self._cost_gap_history: List[float] = []
        self._last_switch_frame = -(10**9)
        self._swap_count = 0

    def set_perspective(self, i_am_p1: bool) -> None:
        self._i_am_p1 = bool(i_am_p1)
        left_seed = 0.25
        right_seed = 0.75
        if self._i_am_p1:
            self._side_seed = {"self": left_seed, "opp": right_seed}
        else:
            self._side_seed = {"self": right_seed, "opp": left_seed}

    def ready_for_policy(self) -> bool:
        return self.palette_locked

    @property
    def last_trace(self) -> Dict[str, Any]:
        return self._last_trace

    # ------------------------------------------------------------------ Main update
    def update(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Any],
        *_,
    ) -> Tuple[
        Optional[Tuple[int, int, int, int]],
        Optional[Tuple[int, int, int, int]],
        bool,
    ]:
        if frame_bgr is None or frame_bgr.size == 0:
            self._last_trace = {"decision": "no_frame"}
            return self.bb_p1, self.bb_p2, self.inited

        self._frame_height, self._frame_width = frame_bgr.shape[:2]
        self._frame_index += 1

        round_grace_active = self._round_grace_remaining > 0
        if round_grace_active:
            self._round_grace_remaining -= 1

        if self._cooldown_frames_remaining > 0:
            self._cooldown_frames_remaining -= 1
        if self._freeze_frames_remaining > 0:
            self._freeze_frames_remaining -= 1
        if self._flip_guard_counter > 0:
            self._flip_guard_counter -= 1

        dets = self._normalize_detections(frame_bgr, detections)
        telemetry: Dict[str, Any] = {
            "frame": self._frame_index,
            "freeze_active": self._freeze_frames_remaining > 0,
            "cooldown_frames": self._cooldown_frames_remaining,
            "swap_guard_blocks": self._swap_guard_blocks,
            "round_grace": self._round_grace_remaining,
        }

        if len(dets) < 2:
            telemetry["decision"] = "insufficient"
            self.palette_locked = self.palette_locked and len(dets) > 0
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        if (
            self._freeze_frames_remaining > 0
            and self._last_assignment["self"] is not None
        ):
            telemetry["decision"] = "freeze_keep"
            telemetry["assignment_indices"] = (
                self._last_assignment["self"],
                self._last_assignment["opp"],
            )
            self._update_outputs(
                self._last_bb["self"],
                self._last_bb["opp"],
            )
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        best = self._choose_assignment(dets)
        best = self._enforce_color_seed(best)
        if best is None:
            telemetry["decision"] = "no_assignment"
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        telemetry["cost_matrix"] = best["matrix"]
        telemetry["assignment_indices"] = best["indices"]
        telemetry["cost_total"] = best["cost"]
        if best.get("seed_forced"):
            telemetry["seed_forced"] = True
        if best["alternate_cost"] is not None:
            telemetry["cost_alt"] = best["alternate_cost"]
            gap = best["alternate_cost"] - best["cost"]
            self._cost_gap_history.append(gap)
            if len(self._cost_gap_history) > 120:
                self._cost_gap_history = self._cost_gap_history[-120:]
            if self._cost_gap_history:
                sorted_gaps = sorted(self._cost_gap_history)
                mid_idx = max(0, int(len(sorted_gaps) * 0.5) - 1)
                p95_idx = max(0, int(len(sorted_gaps) * 0.95) - 1)
                telemetry["gap_p50"] = float(sorted_gaps[mid_idx])
                telemetry["gap_p95"] = float(sorted_gaps[p95_idx])

        requested_swap = self._is_swap_requested(best["indices"])
        swap_block_reason: Optional[str] = None

        if requested_swap:
            if self._cooldown_frames_remaining > 0:
                swap_block_reason = "cooldown"
            elif round_grace_active:
                swap_block_reason = "round_grace"
            elif self._flip_guard_counter > 0:
                swap_block_reason = "flip_guard"

        if swap_block_reason is not None:
            telemetry["decision"] = f"swap_blocked_{swap_block_reason}"
            self._swap_guard_blocks += 1
            telemetry["swap_guard_blocks"] = self._swap_guard_blocks
            telemetry["assignment_indices"] = (
                self._last_assignment["self"],
                self._last_assignment["opp"],
            )
            self._update_outputs(self._last_bb["self"], self._last_bb["opp"])
            self._last_trace = telemetry
            return self.bb_p1, self.bb_p2, self.inited

        if requested_swap:
            telemetry["decision"] = "swap"
            self._cooldown_frames_remaining = self.cfg.cooldown_frames
            self._flip_guard_counter = self.cfg.flip_guard_frames
            self._last_switch_frame = self._frame_index
            self._swap_count += 1
        else:
            telemetry["decision"] = "keep"

        self._apply_assignment(best, frame_bgr, telemetry)

        self._stable_frames = self._stable_frames + 1 if not requested_swap else 0
        if (
            not self.palette_locked
            and self._stable_frames >= self.cfg.flip_guard_frames
        ):
            self.palette_locked = True
        self.inited = True
        telemetry["palette_locked"] = self.palette_locked
        telemetry["swap_count"] = self._swap_count
        self._last_trace = telemetry
        return self.bb_p1, self.bb_p2, self.inited

    # ------------------------------------------------------------------ internals
    def _normalize_detections(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[Any],
    ) -> List[NormalizedDetection]:
        height, width = frame_bgr.shape[:2]
        norm: List[NormalizedDetection] = []
        for idx, det in enumerate(detections):
            bb = det.get("bb") or det.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) < 4:
                continue
            conf = float(det.get("conf", 0.0))
            if conf < self.cfg.min_confidence:
                continue
            clip = _clip_bb(bb, width, height)
            cx, cy = _center(clip)
            color_vec = _color_vector(frame_bgr, clip, self.cfg.hist_bins)
            norm.append(
                NormalizedDetection(
                    bb=clip,
                    conf=conf,
                    center=(cx, cy),
                    color_vec=color_vec,
                    index=idx,
                )
            )

        # ---- CAMBIO: durante warm-up sembramos por lado (izquierda/derecha) ----
        if self._round_grace_remaining > 0:
            # Orden por X ascendente (izquierda primero)
            norm.sort(key=lambda d: d.center[0])
        else:
            # Comportamiento previo: confianza descendente
            norm.sort(key=lambda d: d.conf, reverse=True)

        return norm[:4]

    def _association_cost(
        self,
        identity: str,
        det: NormalizedDetection,
    ) -> float:
        last_bb = self._last_bb[identity]
        iou = _bb_iou(det.bb, last_bb)
        ema = self._ema[identity]
        if det.color_vec is None or ema is None:
            color_dist = 1.0
        else:
            diff = det.color_vec - ema
            color_dist = float(np.linalg.norm(diff))
        norm_x = det.center[0] / max(1.0, float(self._frame_width))
        delta_side = abs(norm_x - self._side_seed[identity])
        cost = (
            self.cfg.assoc_alpha * (1.0 - iou)
            + self.cfg.assoc_beta * color_dist
            + self.cfg.assoc_gamma * delta_side
        )
        return float(cost)

    def _choose_assignment(
        self, dets: List[NormalizedDetection]
    ) -> Optional[Dict[str, Any]]:
        best: Optional[Dict[str, Any]] = None
        best_cost = float("inf")
        for first, second in combinations(range(len(dets)), 2):
            pair = [dets[first], dets[second]]
            matrix = [
                [
                    self._association_cost("self", pair[0]),
                    self._association_cost("self", pair[1]),
                ],
                [
                    self._association_cost("opp", pair[0]),
                    self._association_cost("opp", pair[1]),
                ],
            ]
            perm_keep = matrix[0][0] + matrix[1][1]
            perm_swap = matrix[0][1] + matrix[1][0]
            if perm_keep <= perm_swap:
                cost = perm_keep
                indices = (pair[0].index, pair[1].index)
                alt = perm_swap
            else:
                cost = perm_swap
                indices = (pair[1].index, pair[0].index)
                alt = perm_keep
            if cost < best_cost:
                best_cost = cost
                best = {
                    "pair": pair,
                    "matrix": matrix,
                    "indices": indices,
                    "cost": cost,
                    "alternate_cost": alt,
                }
        return best

    def _is_swap_requested(self, indices: Tuple[int, int]) -> bool:
        if self._last_assignment["self"] is None:
            return False
        prev_self = self._last_assignment["self"]
        prev_opp = self._last_assignment["opp"]
        return not (indices[0] == prev_self and indices[1] == prev_opp)

    def _capture_seed(
        self,
        det_self: NormalizedDetection,
        det_opp: NormalizedDetection,
    ) -> None:
        if self._seed_color["self"] is None and det_self.color_vec is not None:
            self._seed_color["self"] = det_self.color_vec.copy()
        if self._seed_color["opp"] is None and det_opp.color_vec is not None:
            self._seed_color["opp"] = det_opp.color_vec.copy()

    def _enforce_color_seed(
        self, best: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if best is None:
            return None
        if self._seed_color["self"] is None or self._seed_color["opp"] is None:
            return best
        if (
            self._frame_index - self._last_seed_check_frame
            < self._seed_check_interval_frames
        ):
            return best

        pair = best.get("pair")
        indices = best.get("indices")
        if pair is None or len(pair) != 2 or indices is None or len(indices) != 2:
            self._last_seed_check_frame = self._frame_index
            return best

        lookup = {pair[0].index: pair[0], pair[1].index: pair[1]}
        det_self = lookup.get(indices[0])
        det_opp = lookup.get(indices[1])
        if (
            det_self is None
            or det_opp is None
            or det_self.color_vec is None
            or det_opp.color_vec is None
        ):
            self._last_seed_check_frame = self._frame_index
            return best

        seed_self = self._seed_color["self"]
        seed_opp = self._seed_color["opp"]
        if seed_self is None or seed_opp is None:
            self._last_seed_check_frame = self._frame_index
            return best

        cost_keep = _color_distance(det_self.color_vec, seed_self) + _color_distance(
            det_opp.color_vec, seed_opp
        )

        # Evaluate swapped hypothesis
        cost_swap = _color_distance(det_opp.color_vec, seed_self) + _color_distance(
            det_self.color_vec, seed_opp
        )

        forced = False
        if cost_swap + self._seed_margin < cost_keep:
            new_best = dict(best)
            new_best["indices"] = (indices[1], indices[0])
            new_best["seed_forced"] = True
            best = new_best
            forced = True

        self._last_seed_check_frame = self._frame_index
        if forced:
            dbg.cat("info_elena").every(1).log(
                "seed_enforce",
                frame=self._frame_index,
                cost_keep=cost_keep,
                cost_swap=cost_swap,
            )
        return best

    def _apply_assignment(
        self,
        best: Dict[str, Any],
        frame_bgr: np.ndarray,
        telemetry: Dict[str, Any],
    ) -> None:
        decision = telemetry.get("decision")
        # ---------------------- CAMBIO CLAVE ----------------------
        # Respetar los índices devueltos por el evaluador (perm_keep/perm_swap)
        pair = best["pair"]
        idx_self, idx_opp = best.get("indices", (pair[0].index, pair[1].index))

        # Mapear índices -> elementos del par
        by_idx = {pair[0].index: pair[0], pair[1].index: pair[1]}
        det_self = by_idx.get(idx_self, pair[0])
        det_opp = by_idx.get(idx_opp, pair[1])

        if decision == "swap":
            # Aseguramos que el intercambio refleje el cruce de identidades.
            idx_self, idx_opp = idx_opp, idx_self
            det_self, det_opp = det_opp, det_self
            telemetry["assignment_indices"] = (idx_self, idx_opp)
        # ----------------------------------------------------------

        self._last_assignment = {"self": idx_self, "opp": idx_opp}
        self._capture_seed(det_self, det_opp)

        self._update_outputs(det_self.bb, det_opp.bb)
        self._update_freeze(det_self.bb, det_opp.bb)

        if det_self.color_vec is not None:
            self._update_ema("self", det_self.color_vec)
        if det_opp.color_vec is not None:
            self._update_ema("opp", det_opp.color_vec)
        self._decay_ema()

        prev_self_bb = self._last_bb["self"]
        prev_opp_bb = self._last_bb["opp"]
        telemetry["self_center"] = det_self.center
        telemetry["opp_center"] = det_opp.center
        telemetry["self_iou"] = _bb_iou(det_self.bb, prev_self_bb)
        telemetry["opp_iou"] = _bb_iou(det_opp.bb, prev_opp_bb)
        telemetry["ema_age_self"] = self._frame_index - self._ema_last_seen["self"]
        telemetry["ema_age_opp"] = self._frame_index - self._ema_last_seen["opp"]
        telemetry["assignment_indices"] = (
            self._last_assignment["self"],
            self._last_assignment["opp"],
        )

        self._last_bb["self"] = det_self.bb
        self._last_bb["opp"] = det_opp.bb

        # (Opcional) aviso si durante warm-up P1 no queda a la izquierda
        if self._round_grace_remaining > 0 and self.bb_p1 and self.bb_p2:
            if self.bb_p1[0] > self.bb_p2[0]:
                dbg.warn(
                    "[legacy][warmup] P1 no quedó a la izquierda en f=%d",
                    self._frame_index,
                )

    def _update_outputs(
        self,
        self_bb: Optional[Tuple[int, int, int, int]],
        opp_bb: Optional[Tuple[int, int, int, int]],
    ) -> None:
        if self._i_am_p1:
            self.bb_p1 = self_bb
            self.bb_p2 = opp_bb
        else:
            self.bb_p1 = opp_bb
            self.bb_p2 = self_bb

    def _update_freeze(
        self,
        self_bb: Optional[Tuple[int, int, int, int]],
        opp_bb: Optional[Tuple[int, int, int, int]],
    ) -> None:
        if self.cfg.freeze_frames <= 0:
            self._freeze_frames_remaining = 0
            return

        prev_self = self._last_bb["self"]
        prev_opp = self._last_bb["opp"]
        if self_bb is None or opp_bb is None or prev_self is None or prev_opp is None:
            self._freeze_frames_remaining = 0
            return

        iou_self = _bb_iou(self_bb, prev_self)
        iou_opp = _bb_iou(opp_bb, prev_opp)
        if iou_self >= self.cfg.freeze_iou and iou_opp >= self.cfg.freeze_iou:
            self._freeze_frames_remaining = int(self.cfg.freeze_frames)
        else:
            self._freeze_frames_remaining = 0

    def _update_ema(self, identity: str, vec: np.ndarray) -> None:
        if self._ema[identity] is None:
            self._ema[identity] = vec.copy()
        else:
            ema = self._ema[identity]
            assert ema is not None
            alpha = 1.0 / max(1.0, self.cfg.ema_tau)
            ema += alpha * (vec - ema)
        self._ema_last_seen[identity] = self._frame_index

    def _decay_ema(self) -> None:
        for identity in ("self", "opp"):
            if self._ema[identity] is None:
                continue
            if self._frame_index - self._ema_last_seen[identity] > self.cfg.ttl_frames:
                self._ema[identity] = None


# Backwards compatibility alias expected by adapters
__all__ = [
    "IdentityTrackerConfig",
    "LegacyIdentityTracker",
    "hs_hist_from_roi_bgr",
]
