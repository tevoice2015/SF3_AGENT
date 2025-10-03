# runtime/tracker.py
"""
Identity tracking for SF3 runtime (robust, v7+ parity):
- Portrait-anchored initialization with margin.
- Frame-to-frame association via IoU + body appearance (HS torso) + HUD portraits + IAM-aware anchors.
- Palette lock after consistent appearance; policy readiness gate exposed.
- Watchdog: top-2 overlap freeze; sustained swap suspicion.
- Proactive re-anchoring / re-init with cooldown.
- Accepts mixed detector formats (tuples or dicts), supports up to top-3 fighters.

Public API (kept stable):
  - hs_hist_from_roi_bgr(roi_bgr) -> np.ndarray | None
  - IdentityTracker.set_perspective(i_am_p1: bool) -> None
  - IdentityTracker.ready_for_policy() -> bool
  - IdentityTracker.update(frame_bgr, dets, face_p1_hist, face_p2_hist) -> (bb_p1, bb_p2, inited)

Where:
  dets may be any of:
    [( (x,y,w,h), conf ), ...]
    [( (x,y,w,h), conf, cls_id ), ...]
    [ {'bb':(x,y,w,h),'conf':c,'cls':id} , ... ]
    [ {'bb':(x,y,w,h),'conf':c,'cls_id':id} , ... ]

Notes:
- This file is self-contained; if a config module exists, values are imported, otherwise sane defaults apply.
"""

from __future__ import annotations
from typing import Tuple, Optional, List, Any
import numpy as np
import cv2
import time

# ---------------- Optional config import ----------------
try:
    # Expected optional module path (project-specific). Fallbacks below.
    from sf3_agent.runtime.config_identity import (  # type: ignore
        IOU_GATE,
        APPEAR_W,
        PORTRAIT_W,
        ANCHOR_ME_W,
        ANCHOR_OPP_W,
        FEAT_EMA,
        LOCK_FRAMES,
        LOST_TOL,
        TOP2_MAX_IOU,
        TOP2_MIN_AVG_CONF,
        WD_MARGIN,
        WD_SUSTAIN_MS,
        STABLE_REINIT_SEC,
        UNLOCK_TOL_SEC,
        REINIT_COOLDOWN_SEC,
    )
except Exception:
    # Defaults aligned with the best-performing monolithic variants
    IOU_GATE = 0.02
    APPEAR_W = 0.50
    PORTRAIT_W = 0.25
    ANCHOR_ME_W = 0.28
    ANCHOR_OPP_W = 0.12
    FEAT_EMA = 0.90
    LOCK_FRAMES = 12
    LOST_TOL = 16
    TOP2_MAX_IOU = 0.50
    TOP2_MIN_AVG_CONF = 0.35
    WD_MARGIN = 0.08  # swap suspicion margin
    WD_SUSTAIN_MS = 1500  # ms over which suspicion must persist
    STABLE_REINIT_SEC = 60.0  # proactive re-anchor after stability
    UNLOCK_TOL_SEC = 3.0  # policy safety grace after init
    REINIT_COOLDOWN_SEC = 8.0  # avoid re-init thrash

# ---------------- Basic constants ----------------
BASE_W, BASE_H = 384, 224
SAT_MIN, VAL_MIN = 40, 40
H_BINS, S_BINS = 24, 24
BODY_PATCH_SCALE = (0.65, 0.70)
TORSO_UP_BIAS = -0.08

# ---------------- No-op logger (optional) ----------------
try:
    # If project provides a logger at sf3_agent.common.debug or sf3_agent.dbg
    from sf3_agent import dbg  # type: ignore
except Exception:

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


# ---------------- Geometry utilities ----------------
def _clip_bb(
    x: float, y: float, w: float, h: float, W_: int = BASE_W, H_: int = BASE_H
) -> Tuple[int, int, int, int]:
    xi = max(0, min(int(round(x)), W_ - 1))
    yi = max(0, min(int(round(y)), H_ - 1))
    wi = max(1, min(int(round(w)), W_ - xi))
    hi = max(1, min(int(round(h)), H_ - yi))
    return xi, yi, wi, hi


def _iou(
    a: Optional[Tuple[int, int, int, int]], b: Optional[Tuple[int, int, int, int]]
) -> float:
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1.0, union)


def _torso_center_patch(
    rect: Tuple[int, int, int, int], scale=BODY_PATCH_SCALE, up_bias=TORSO_UP_BIAS
) -> Tuple[int, int, int, int]:
    x, y, w, h = rect
    sx, sy = scale
    cx = x + 0.5 * w
    cy = y + 0.5 * h + up_bias * h
    wi = max(1, int(sx * w))
    hi = max(1, int(sy * h))
    xi = int(cx - 0.5 * wi)
    yi = int(cy - 0.5 * hi)
    return _clip_bb(xi, yi, wi, hi)


# ---------------- Appearance (HS histograms) ----------------
def _hs_hist_from_bb(hsv_img: np.ndarray, bb: Optional[Tuple[int, int, int, int]]):
    if bb is None:
        return None
    xi, yi, wi, hi = _torso_center_patch(bb)
    if wi <= 0 or hi <= 0:
        return None
    patch = hsv_img[yi : yi + hi, xi : xi + wi]
    if patch.size == 0:
        return None
    s = patch[:, :, 1]
    v = patch[:, :, 2]
    m = np.logical_and(s >= SAT_MIN, v >= VAL_MIN).astype(np.uint8) * 255
    hist = cv2.calcHist([patch], [0, 1], m, [H_BINS, S_BINS], [0, 180, 0, 256])
    hist = hist.astype(np.float32)
    hist /= float(hist.sum()) + 1e-6
    return hist


def hs_hist_from_roi_bgr(roi_bgr: np.ndarray):
    """Public helper used by main_loop to compute portrait histograms from HUD crops."""
    if roi_bgr is None or roi_bgr.size == 0:
        return None
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    m = np.logical_and(s >= SAT_MIN, v >= VAL_MIN).astype(np.uint8) * 255
    hist = cv2.calcHist([hsv], [0, 1], m, [H_BINS, S_BINS], [0, 180, 0, 256])
    hist = hist.astype(np.float32)
    hist /= float(hist.sum()) + 1e-6
    return hist


def _sim_from_hist(a, b) -> float:
    if a is None or b is None:
        return 0.0
    # Histogram intersection is robust enough here
    return float(cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT))


# ---------------- Kalman filter ----------------
class _Kalman2D:
    def __init__(self, x: float, y: float):
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 200.0
        self.F = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.Q = np.diag([0.01, 0.01, 2.0, 2.0]).astype(np.float32)
        self.R = np.diag([6.0, 6.0]).astype(np.float32)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, zx: float, zy: float):
        z = np.array([[zx], [zy]], dtype=np.float32)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        identity = np.eye(4, dtype=np.float32)
        self.P = (identity - K @ self.H) @ self.P

    def pos(self) -> Tuple[float, float]:
        return float(self.x[0, 0]), float(self.x[1, 0])


# ---------------- Identity Tracker ----------------
class IdentityTracker:
    def __init__(self):
        # State
        self.inited: bool = False
        self.bb_p1: Optional[Tuple[int, int, int, int]] = None
        self.bb_p2: Optional[Tuple[int, int, int, int]] = None
        self.k_p1: Optional[_Kalman2D] = None
        self.k_p2: Optional[_Kalman2D] = None
        self.hist_p1 = None
        self.hist_p2 = None

        # Anchors (IAM aware)
        self.anchor_me = None
        self.anchor_opp = None
        self._i_am_p1: bool = True

        # Stabilization
        self.palette_locked: bool = False
        self.lock_counter: int = 0
        self.miss_p1: int = 0
        self.miss_p2: int = 0

        # Watchdog/proactive
        self._last_init_ts: float = 0.0
        self._stable_since: Optional[float] = None
        self._last_reinit_ts: float = 0.0
        self._swap_suspect_ts: Optional[float] = None

    # ----- Perspective -----
    def set_perspective(self, i_am_p1: bool) -> None:
        """Declare which side the bot controls to weight anchors appropriately."""
        self._i_am_p1 = bool(i_am_p1)

    # ----- Public readiness gate -----
    def ready_for_policy(self) -> bool:
        """Safe condition to start policy even if palette lock hasn't tripped yet."""
        now = time.time()
        if self.palette_locked:
            return True
        if self._last_init_ts and (now - self._last_init_ts) >= UNLOCK_TOL_SEC:
            return True
        return False

    # ----- Internals -----
    def _pred_box(
        self, kf: Optional[_Kalman2D], last_bb: Optional[Tuple[int, int, int, int]]
    ):
        if kf is None or last_bb is None:
            return None
        px, py = kf.pos()
        w, h = last_bb[2], last_bb[3]
        x = px - w / 2.0
        y = py - h / 2.0
        return _clip_bb(x, y, w, h)

    def _filter_top_candidates(
        self, dets: List[Any], k: int = 3
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Normalize to fighters list of ((x,y,w,h), conf)."""
        out: List[Tuple[Tuple[int, int, int, int], float]] = []
        for d in dets or []:
            if d is None:
                continue
            if isinstance(d, dict):
                bb = d.get("bb") or d.get("bbox") or d.get("rect")
                conf = float(d.get("conf", 0.0))
                cls = d.get("cls_id", d.get("cls", None))
                if cls is not None and int(cls) != 0:
                    continue  # keep only fighters
                if bb is None:
                    continue
                out.append((tuple(bb), conf))  # type: ignore
            else:
                # tuple-like
                if len(d) >= 3:
                    bb, conf, cls = d[0], float(d[1]), int(d[2])
                    if cls != 0:
                        continue
                    out.append((bb, conf))
                elif len(d) >= 2:
                    bb, conf = d[0], float(d[1])
                    out.append((bb, conf))
        out.sort(key=lambda x: float(x[1]), reverse=True)
        return out[:k]

    def _set_anchors_from_feats(self, f1, f2):
        if self._i_am_p1:
            self.anchor_me = f1.copy() if f1 is not None else None
            self.anchor_opp = f2.copy() if f2 is not None else None
        else:
            self.anchor_me = f2.copy() if f2 is not None else None
            self.anchor_opp = f1.copy() if f1 is not None else None

    def _init_common(self, p1_candidate, p2_candidate, f1, f2) -> None:
        self.bb_p1, self.bb_p2 = p1_candidate, p2_candidate
        cx1 = self.bb_p1[0] + self.bb_p1[2] / 2.0
        cy1 = self.bb_p1[1] + self.bb_p1[3] / 2.0
        cx2 = self.bb_p2[0] + self.bb_p2[2] / 2.0
        cy2 = self.bb_p2[1] + self.bb_p2[3] / 2.0
        self.k_p1 = _Kalman2D(cx1, cy1)
        self.k_p2 = _Kalman2D(cx2, cy2)
        self.hist_p1, self.hist_p2 = f1, f2
        self._set_anchors_from_feats(f1, f2)
        self.miss_p1 = 0
        self.miss_p2 = 0
        self.inited = True
        self.palette_locked = False
        self.lock_counter = 0
        self._last_init_ts = time.time()
        self._stable_since = None
        dbg.debug("id.init", p1=self.bb_p1, p2=self.bb_p2)

    def _try_init(self, dets, hsv_img, face_p1_hist, face_p2_hist) -> bool:
        if len(dets) < 2:
            return False
        (bbA, _), (bbB, _) = dets[0], dets[1]
        fA = _hs_hist_from_bb(hsv_img, bbA)
        fB = _hs_hist_from_bb(hsv_img, bbB)
        sA_p1 = _sim_from_hist(fA, face_p1_hist)
        sB_p1 = _sim_from_hist(fB, face_p1_hist)
        sA_p2 = _sim_from_hist(fA, face_p2_hist)
        sB_p2 = _sim_from_hist(fB, face_p2_hist)
        MARGIN = 0.05
        if sA_p1 + sB_p2 > sB_p1 + sA_p2 + MARGIN:
            self._init_common(bbA, bbB, fA, fB)
            return True
        if sB_p1 + sA_p2 > sA_p1 + sB_p2 + MARGIN:
            self._init_common(bbB, bbA, fB, fA)
            return True
        return False

    def _score_perm(
        self, bb1, bb2, f1, f2, p1_pred, p2_pred, face_p1_hist, face_p2_hist
    ) -> Tuple[float, float, float]:
        iou1 = _iou(p1_pred, bb1) if p1_pred is not None else _iou(self.bb_p1, bb1)
        iou2 = _iou(p2_pred, bb2) if p2_pred is not None else _iou(self.bb_p2, bb2)
        base = iou1 + iou2
        s_body = _sim_from_hist(f1, self.hist_p1) + _sim_from_hist(f2, self.hist_p2)
        s_face = _sim_from_hist(f1, face_p1_hist) + _sim_from_hist(f2, face_p2_hist)
        # IAM-aware anchors
        if self._i_am_p1:
            s_anchor = ANCHOR_ME_W * _sim_from_hist(
                f1, self.anchor_me
            ) + ANCHOR_OPP_W * _sim_from_hist(f2, self.anchor_opp)
        else:
            s_anchor = ANCHOR_ME_W * _sim_from_hist(
                f2, self.anchor_me
            ) + ANCHOR_OPP_W * _sim_from_hist(f1, self.anchor_opp)
        score = base + APPEAR_W * s_body + PORTRAIT_W * s_face + s_anchor
        if self.palette_locked:
            score += 0.15 * s_body
        return score, iou1, iou2

    def _watchdog_top2_overlap(
        self, norm_dets: List[Tuple[Tuple[int, int, int, int], float]]
    ) -> bool:
        """Return True if we should freeze reassignment this frame due to heavy top2 overlap."""
        if len(norm_dets) < 2:
            return False
        (bb1, c1), (bb2, c2) = norm_dets[0], norm_dets[1]
        avg_conf = 0.5 * (float(c1) + float(c2))
        if _iou(bb1, bb2) > TOP2_MAX_IOU and avg_conf >= TOP2_MIN_AVG_CONF:
            dbg.debug("id.wd.top2_overlap", iou=_iou(bb1, bb2), avg_conf=avg_conf)
            return True
        return False

    def _maybe_mark_swap_suspect(self, f1, f2, face_p1_hist, face_p2_hist) -> None:
        """Mark swap suspicion if cross-portrait fit persistently better by WD_MARGIN."""
        # Current mapping fit vs cross mapping
        fit_cur = _sim_from_hist(f1, face_p1_hist) + _sim_from_hist(f2, face_p2_hist)
        fit_x = _sim_from_hist(f1, face_p2_hist) + _sim_from_hist(f2, face_p1_hist)
        if (fit_x - fit_cur) > WD_MARGIN:
            if self._swap_suspect_ts is None:
                self._swap_suspect_ts = time.time()
            # else keep timer running
        else:
            self._swap_suspect_ts = None

    def _cooldown_ok(self) -> bool:
        return (time.time() - self._last_reinit_ts) >= REINIT_COOLDOWN_SEC

    # ----- Main update -----
    def update(
        self, frame_bgr: np.ndarray, dets: List[Any], face_p1_hist, face_p2_hist
    ):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        norm_dets = self._filter_top_candidates(dets, k=3)

        # Not initialized: try robust portrait-based init
        if not self.inited:
            if len(norm_dets) < 2:
                self.miss_p1 += 1
                self.miss_p2 += 1
                return self.bb_p1, self.bb_p2, False
            ok = self._try_init(norm_dets, hsv, face_p1_hist, face_p2_hist)
            return self.bb_p1, self.bb_p2, ok

        # Predict motion
        if self.k_p1 is not None:
            self.k_p1.predict()
        if self.k_p2 is not None:
            self.k_p2.predict()
        p1_pred = self._pred_box(self.k_p1, self.bb_p1)
        p2_pred = self._pred_box(self.k_p2, self.bb_p2)

        # Watchdog: heavy top2 overlap -> freeze reassignment
        freeze_now = self._watchdog_top2_overlap(norm_dets)

        # If not enough candidates, keep inertia & count misses
        if len(norm_dets) < 2 or freeze_now:
            self.miss_p1 += 1
            self.miss_p2 += 1
            if (
                self.miss_p1 >= LOST_TOL or self.miss_p2 >= LOST_TOL
            ) and self._cooldown_ok():
                self.inited = False
                self._last_reinit_ts = time.time()
                dbg.warn("id.reinit.miss_or_freeze")
            return self.bb_p1, self.bb_p2, True

        # Build candidates
        cands = [d[0] for d in norm_dets]
        feats = [_hs_hist_from_bb(hsv, bb) for bb in cands]

        # Evaluate permutations (i->P1, j->P2)
        best = (None, None, -1e9, 0.0, 0.0)
        n = len(cands)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                bb1, bb2 = cands[i], cands[j]
                f1, f2 = feats[i], feats[j]
                score, iou1, iou2 = self._score_perm(
                    bb1, bb2, f1, f2, p1_pred, p2_pred, face_p1_hist, face_p2_hist
                )
                if score > best[2]:
                    best = (i, j, score, iou1, iou2)

        i1, i2, score, iou1_now, iou2_now = best
        if i1 is None or i2 is None:
            self.miss_p1 += 1
            self.miss_p2 += 1
            if (
                self.miss_p1 >= LOST_TOL or self.miss_p2 >= LOST_TOL
            ) and self._cooldown_ok():
                self.inited = False
                self._last_reinit_ts = time.time()
                dbg.warn("id.reinit.no_perm")
            return self.bb_p1, self.bb_p2, True

        # Quality gate
        if (iou1_now < IOU_GATE and iou2_now < IOU_GATE) and score < 0.6:
            self.miss_p1 += 1
            self.miss_p2 += 1
            if (
                self.miss_p1 >= LOST_TOL or self.miss_p2 >= LOST_TOL
            ) and self._cooldown_ok():
                self.inited = False
                self._last_reinit_ts = time.time()
                dbg.warn("id.reinit.low_quality")
            return self.bb_p1, self.bb_p2, True

        # Commit
        bb1 = cands[i1]
        bb2 = cands[i2]
        self.bb_p1, self.bb_p2 = bb1, bb2
        self.miss_p1 = 0
        self.miss_p2 = 0

        # Kalman updates
        cx1 = bb1[0] + bb1[2] / 2.0
        cy1 = bb1[1] + bb1[3] / 2.0
        cx2 = bb2[0] + bb2[2] / 2.0
        cy2 = bb2[1] + bb2[3] / 2.0
        if self.k_p1 is None:
            self.k_p1 = _Kalman2D(cx1, cy1)
        if self.k_p2 is None:
            self.k_p2 = _Kalman2D(cx2, cy2)
        self.k_p1.update(cx1, cy1)
        self.k_p2.update(cx2, cy2)

        # Palette updating & lock (only when boxes not heavily overlapping)
        if _iou(self.bb_p1, self.bb_p2) < 0.20:
            f1, f2 = feats[i1], feats[i2]
            if f1 is not None:
                self.hist_p1 = (
                    f1
                    if self.hist_p1 is None
                    else (FEAT_EMA * self.hist_p1 + (1.0 - FEAT_EMA) * f1)
                )
                self.hist_p1 /= self.hist_p1.sum() + 1e-6
            if f2 is not None:
                self.hist_p2 = (
                    f2
                    if self.hist_p2 is None
                    else (FEAT_EMA * self.hist_p2 + (1.0 - FEAT_EMA) * f2)
                )
                self.hist_p2 /= self.hist_p2.sum() + 1e-6

            # Lock counter via total body fit to histories
            total_body_fit = _sim_from_hist(f1, self.hist_p1) + _sim_from_hist(
                f2, self.hist_p2
            )
            if total_body_fit > (1.40 - WD_MARGIN):
                self.lock_counter += 1
            else:
                self.lock_counter = max(0, self.lock_counter - 1)
            if self.lock_counter >= LOCK_FRAMES:
                if not self.palette_locked:
                    self._stable_since = time.time()
                self.palette_locked = True

        # Swap suspicion tracking
        self._maybe_mark_swap_suspect(feats[i1], feats[i2], face_p1_hist, face_p2_hist)

        # Proactive re-anchor / re-init
        now = time.time()

        # (A) If stably locked for long, refresh anchors (no hard re-init)
        if (
            self.palette_locked
            and self._stable_since
            and (now - self._stable_since) >= STABLE_REINIT_SEC
            and self._cooldown_ok()
        ):
            # Refresh anchors from current running appearance
            if self._i_am_p1:
                self.anchor_me = (
                    self.hist_p1.copy() if self.hist_p1 is not None else self.anchor_me
                )
                self.anchor_opp = (
                    self.hist_p2.copy() if self.hist_p2 is not None else self.anchor_opp
                )
            else:
                self.anchor_me = (
                    self.hist_p2.copy() if self.hist_p2 is not None else self.anchor_me
                )
                self.anchor_opp = (
                    self.hist_p1.copy() if self.hist_p1 is not None else self.anchor_opp
                )
            self._stable_since = now  # restart stability window
            dbg.info("id.reanchor.stable_refresh")

        # (B) Sustained swap suspicion -> full re-init like start (if cooldown ok)
        if (
            self._swap_suspect_ts is not None
            and ((now - self._swap_suspect_ts) * 1000.0) >= WD_SUSTAIN_MS
            and self._cooldown_ok()
        ):
            # try re-map again using portraits on the current top dets
            ok = self._try_init(norm_dets, hsv, face_p1_hist, face_p2_hist)
            self._last_reinit_ts = now
            self._swap_suspect_ts = None
            if ok:
                dbg.warn("id.reinit.swap_suspect")
                return self.bb_p1, self.bb_p2, True

        return self.bb_p1, self.bb_p2, True
