from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple
import math
import numpy as np

# Tipos/base del proyecto
from .types import (
    IdentityV3Config,
    IdentityDecision,
    IdentityTrace,
    DetectionLite,
    IdentityBuffers,
    BBox,
)

# Dependencias internas
from .motion import iou, ab_predict, ab_update, pred_bbox
from .appearance import hsv_histogram  # 2D (H,S)
from .events import apply_black_gate
from .pair_state import ViterbiWindow  # compat (no Viterbi real aquí)


# =========================
# Parámetros y defaults
# =========================
DEFAULTS = {
    # Warm-up & anclas (solo aquí se usa lado izquierda/derecha)
    "warmup_frames": 18,
    "warmup_frames_max": 30,
    "anchor_min_samples": 6,
    "early_iou_max": 0.18,
    "hist_bins": 16,
    "post_warmup_freeze_frames": 30,
    # Mezcla de cues
    "w_color": 0.6,
    "w_shape": 0.2,
    "w_motion": 0.2,
    "w_parts": {"torso": 0.5, "pants": 0.3, "fine": 0.2},
    # Freeze / encime
    "iou_freeze": 0.48,
    "iou_freeze_critical": 0.50,
    # Decisión, recuperación e histéresis
    "gamma_decision": 0.18,
    "gamma_recover": 0.14,
    "gamma_revert": 0.22,
    "reanchor_trigger_frames": 8,
    "cooldown_seconds": 1.00,
    "fps": 60,
    # Debounce / anti micro-swap
    "gap_deadband": 0.12,
    "center_deadband_px": 6,
    "debounce_frames": 2,
    # EMA conservadora
    "ema_alpha": 0.05,
    "drift_cap": 0.02,
    # --------- Anchor-Lock + Swap-Gates ----------
    "near_ratio": 0.10,  # ~10% del ancho → NEAR
    "far_ratio": 0.30,  # ~30% del ancho → FAR (bloquea swaps)
    "min_cross_iou": 0.05,
    "anchor_lock_enabled": True,
    "swap_margin_boost": 0.06,
    "debounce_boost": 1,
    # --------- Defensas SA/bordes/visibilidad ----------
    "edge_guard_ratio": 0.04,  # 4% del ancho/alto: zona de borde
    "min_parts_visible": 2,  # mínimo de bandas (torso/pants/fine) visibles
    "min_area_ratio": 0.006,  # área mínima bbox vs área frame para considerarlo visible
    "low_vis_lock_frames": 24,  # lock temporal (~0.4s @60fps)
    # --------- BOTH-VISIBLE / CROSS-EVENT ----------
    "swap_require_both_visible": True,
    "vis_swap_min_streak": 3,  # #frames seguidos de buena visibilidad por jugador para permitir swap
    "cross_grace_frames": 18,  # ventana tras detectar cruce LR válido
    "require_cross_or_iou": True,  # exigir cruce reciente o IOU >= min_cross_iou
    # --------- NUEVO: Anchor-Concordance ----------
    "require_anchor_agreement": True,  # exigir que ancla concuerde con la hipótesis ganadora
    "anchor_agree_margin": 0.10,  # margen mínimo en score de ancla para autorizar swap
    # (opcional) bloquear si el ancla discrepa fuertemente
    "anchor_disagree_block_margin": 0.22,
}


# =========================
# Utilidades de imagen/feats
# =========================
def _clip(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def _roi_from_bbox(frame: np.ndarray, b: BBox) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    x1 = _clip(int(b.x1), 0, W - 1)
    y1 = _clip(int(b.y1), 0, H - 1)
    x2 = _clip(int(b.x2), 0, W - 1)
    y2 = _clip(int(b.y2), 0, H - 1)
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame[y1:y2, x1:x2]
    return roi if roi.size > 0 else None


def _parts(frame: np.ndarray, b: BBox) -> Dict[str, Optional[np.ndarray]]:
    """
    Divide la bbox en tres bandas robustas a escala:
      - torso: 20–80% ancho, 15–55% alto
      - pants: 25–75% ancho, 55–80% alto
      - fine : 20–80% ancho, 05–20% alto
    """
    roi = _roi_from_bbox(frame, b)
    if roi is None:
        return {"torso": None, "pants": None, "fine": None}
    h, w = roi.shape[:2]
    if h < 8 or w < 8:
        return {"torso": None, "pants": None, "fine": None}

    ty1, ty2 = int(0.15 * h), int(0.55 * h)
    tx1, tx2 = int(0.20 * w), int(0.80 * w)
    py1, py2 = int(0.55 * h), int(0.80 * h)
    px1, px2 = int(0.25 * w), int(0.75 * w)
    fy1, fy2 = int(0.05 * h), int(0.20 * h)
    fx1, fx2 = int(0.20 * w), int(0.80 * w)

    torso = roi[ty1:ty2, tx1:tx2] if ty2 > ty1 and tx2 > tx1 else None
    pants = roi[py1:py2, px1:px2] if py2 > py1 and px2 > px1 else None
    fine = roi[fy1:fy2, fx1:fx2] if fy2 > fy1 and fx2 > fx1 else None
    return {"torso": torso, "pants": pants, "fine": fine}


def _hist_or_uniform(img: Optional[np.ndarray], bins: int) -> List[float]:
    if img is None or img.size == 0:
        v = [1.0] + [0.0] * (bins * bins - 1)
        return v
    return hsv_histogram(img.astype(np.uint8), bins=bins)


def _shape_feats(b: BBox) -> List[float]:
    w = max(1.0, b.w())
    h = max(1.0, b.h())
    ar = w / h
    comp = math.hypot(w, h) / math.sqrt(w * h)  # proxy de “compactness”
    return [float(ar), float(comp)]


def _kps_simple(b: BBox) -> List[float]:
    """5 puntos normalizados en la bbox (centro + bordes)"""
    w = max(1e-6, b.w())
    h = max(1e-6, b.h())
    cx = (b.cx() - b.x1) / w
    cy = (b.cy() - b.y1) / h
    return [float(cx), float(cy), 0.0, 1.0, 0.0, 1.0]


def _median_vec(rows: List[List[float]]) -> List[float]:
    arr = np.asarray(rows, dtype=np.float32)
    return np.median(arr, axis=0).tolist()


def _bhattacharyya_dist(p: List[float], q: List[float]) -> float:
    p_arr = np.asarray(p, dtype=np.float32)
    q_arr = np.asarray(q, dtype=np.float32)
    bc = float(np.sum(np.sqrt(p_arr * q_arr)))
    bc = float(np.clip(bc, 1e-6, 1.0))
    return float(math.sqrt(1.0 - bc))  # [0,1]


def _l1(a: List[float], b: List[float]) -> float:
    return float(
        np.sum(
            np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))
        )
    )


def _ema_update(
    base: List[float], obs: List[float], alpha: float, drift_cap: float
) -> List[float]:
    """EMA con límite de deriva L1 por componente."""
    base_arr = np.asarray(base, dtype=np.float32)
    obs_arr = np.asarray(obs, dtype=np.float32)
    delta = (obs_arr - base_arr) * alpha
    capped = np.clip(delta, -drift_cap, drift_cap)
    return (base_arr + capped).tolist()


# =========================
# Tracker
# =========================
@dataclass
class IdentityTrackerV3:
    cfg: IdentityV3Config
    state: IdentityBuffers = field(default_factory=IdentityBuffers)
    vt: ViterbiWindow = field(init=False)  # compat

    # Warm-up / anclas
    _anchors_built: bool = field(default=False, init=False)
    _warmup_left: int = field(default=DEFAULTS["warmup_frames"], init=False)
    _warmup_max: int = field(default=DEFAULTS["warmup_frames_max"], init=False)
    _buf_A: List[Dict[str, List[float]]] = field(default_factory=list, init=False)
    _buf_B: List[Dict[str, List[float]]] = field(default_factory=list)
    _anchor_P1: Dict[str, List[float]] = field(default_factory=dict, init=False)
    _anchor_P2: Dict[str, List[float]] = field(default_factory=dict, init=False)

    # Firmas actuales (EMA desde ancla)
    _sig_P1: Dict[str, List[float]] = field(default_factory=dict, init=False)
    _sig_P2: Dict[str, List[float]] = field(default_factory=dict, init=False)

    # Control / recuperación
    _uncertain_streak: int = field(default=0, init=False)
    _cooldown_left: int = field(default=0, init=False)
    _last_switch_idx: int = field(default=-10_000, init=False)
    _want_state_prev: Optional[int] = field(default=None, init=False)
    _want_streak: int = field(default=0, init=False)
    _post_warmup_freeze_left: int = field(
        default=DEFAULTS["post_warmup_freeze_frames"], init=False
    )

    # --------- estado Anchor-Lock / SA & visibilidad ----------
    _anchor_lock_enabled: bool = field(
        default=DEFAULTS["anchor_lock_enabled"], init=False
    )
    _low_vis_lock_left: int = field(
        default=0, init=False
    )  # lock temporal tras baja visibilidad

    # --------- memoria de visibilidad y cruces ----------
    _visP1_good_streak: int = field(default=0, init=False)
    _visP2_good_streak: int = field(default=0, init=False)
    _lr_sign: Optional[int] = field(default=None, init=False)  # signo de (cxP1 - cxP2)
    _cross_grace_left: int = field(
        default=0, init=False
    )  # frames restantes con “cruce reciente”

    # Métricas
    _metrics: Dict[str, int] = field(
        default_factory=lambda: {
            "swaps": 0,
            "reanchors": 0,
            "freezes": 0,
            "uncertain_frames": 0,
            "edge_guard_frames": 0,
            "low_vis_frames": 0,
            "low_vis_locks": 0,
            "cross_events": 0,
            "anchor_gate_blocks": 0,  # NUEVO
        }
    )

    def __post_init__(self):
        self.vt = ViterbiWindow(self.cfg.window)
        # Ajustes desde cfg
        self._warmup_left = int(
            getattr(self.cfg, "warmup_frames", DEFAULTS["warmup_frames"])
        )
        self._warmup_max = int(
            getattr(self.cfg, "warmup_frames_max", DEFAULTS["warmup_frames_max"])
        )
        self._post_warmup_freeze_left = int(
            getattr(
                self.cfg,
                "post_warmup_freeze_frames",
                DEFAULTS["post_warmup_freeze_frames"],
            )
        )
        self._anchor_lock_enabled = bool(
            getattr(self.cfg, "anchor_lock_enabled", DEFAULTS["anchor_lock_enabled"])
        )
        print(
            "[identity] V3 anchors + Anchor-Lock + near/corridor + edge/lowvis "
            "+ BOTH-VISIBLE + CROSS-EVENT + ANCHOR-CONCORDANCE + EMA asimetrica "
            "+ debounce + cooldown + recovery"
        )

    # ------------ ciclo de vida de round ------------
    def reset_round(self):
        self.state = IdentityBuffers()
        self.vt = ViterbiWindow(self.cfg.window)
        self.state.sideprior_frames_left = self.cfg.priors.side_frames
        self._anchors_built = False
        self._warmup_left = int(
            getattr(self.cfg, "warmup_frames", DEFAULTS["warmup_frames"])
        )
        self._warmup_max = int(
            getattr(self.cfg, "warmup_frames_max", DEFAULTS["warmup_frames_max"])
        )
        self._buf_A.clear()
        self._buf_B.clear()
        self._anchor_P1.clear()
        self._anchor_P2.clear()
        self._sig_P1.clear()
        self._sig_P2.clear()
        self._uncertain_streak = 0
        self._cooldown_left = 0
        self._last_switch_idx = -10_000
        self._want_state_prev = None
        self._want_streak = 0
        self._post_warmup_freeze_left = int(
            getattr(
                self.cfg,
                "post_warmup_freeze_frames",
                DEFAULTS["post_warmup_freeze_frames"],
            )
        )
        self._low_vis_lock_left = 0
        self._visP1_good_streak = 0
        self._visP2_good_streak = 0
        self._lr_sign = None
        self._cross_grace_left = 0

    # ------------ extracción de features ------------
    def _extract_feats(
        self, frame: np.ndarray, b: BBox, bins: int
    ) -> Dict[str, List[float]]:
        parts = _parts(frame, b)
        feats: Dict[str, List[float]] = {}
        feats["torso"] = _hist_or_uniform(parts["torso"], bins)
        feats["pants"] = _hist_or_uniform(parts["pants"], bins)
        feats["fine"] = _hist_or_uniform(parts["fine"], bins)
        feats["shape"] = _shape_feats(b)
        feats["kps"] = _kps_simple(b)
        feats["bbox_xyxy"] = [b.x1, b.y1, b.x2, b.y2]
        return feats

    def _aggregate_anchor(
        self, buf: List[Dict[str, List[float]]]
    ) -> Dict[str, List[float]]:
        keys = buf[0].keys()
        out: Dict[str, List[float]] = {}
        for k in keys:
            out[k] = _median_vec([d[k] for d in buf if k in d])
        return out

    # ------------ scoring de hipótesis ------------
    def _color_dist(
        self,
        f: Dict[str, List[float]],
        a: Dict[str, List[float]],
        w_parts: Dict[str, float],
    ) -> float:
        d_t = _bhattacharyya_dist(f["torso"], a["torso"])
        d_p = _bhattacharyya_dist(f["pants"], a["pants"])
        d_f = _bhattacharyya_dist(f["fine"], a["fine"])
        return w_parts["torso"] * d_t + w_parts["pants"] * d_p + w_parts["fine"] * d_f

    def _shape_dist(
        self, f: Dict[str, List[float]], a: Dict[str, List[float]]
    ) -> float:
        return 0.5 * abs(f["shape"][0] - a["shape"][0]) + 0.5 * abs(
            f["shape"][1] - a["shape"][1]
        )

    def _kps_dist(self, f: Dict[str, List[float]], a: Dict[str, List[float]]) -> float:
        return _l1(f["kps"], a["kps"])

    def _motion_coherence(
        self, prev_bbox: BBox, cur_bbox: BBox, prev_vel: Tuple[float, float]
    ) -> float:
        vx_prev, vy_prev = prev_vel
        dx = cur_bbox.cx() - prev_bbox.cx()
        dy = cur_bbox.cy() - prev_bbox.cy()
        n1 = math.hypot(vx_prev, vy_prev) + 1e-6
        n2 = math.hypot(dx, dy) + 1e-6
        cos = (vx_prev * dx + vy_prev * dy) / (n1 * n2)
        return float(max(-1.0, min(1.0, cos)))  # [-1,1]

    def _hypothesis_score(
        self,
        fA: Dict[str, List[float]],
        fB: Dict[str, List[float]],
        sigP1: Dict[str, List[float]],
        sigP2: Dict[str, List[float]],
        prevP1: BBox,
        prevP2: BBox,
        prevV1: Tuple[float, float],
        prevV2: Tuple[float, float],
        w_color: float,
        w_shape: float,
        w_motion: float,
        w_parts: Dict[str, float],
    ) -> float:
        # distancias (menor mejor) → convertimos a score negativo
        dA_color = self._color_dist(fA, sigP1, w_parts)
        dB_color = self._color_dist(fB, sigP2, w_parts)
        dA_shape = self._shape_dist(fA, sigP1)
        dB_shape = self._shape_dist(fB, sigP2)
        dA_kps = self._kps_dist(fA, sigP1)
        dB_kps = self._kps_dist(fB, sigP2)
        d_color = 0.5 * (dA_color + dB_color)
        d_shape = 0.5 * (
            (dA_shape + dB_shape) + 0.25 * (dA_kps + dB_kps)
        )  # leve aporte kps

        # coherencia de movimiento (mayor mejor)
        curA = BBox(*fA["bbox_xyxy"])
        curB = BBox(*fB["bbox_xyxy"])
        cohA = self._motion_coherence(prevP1, curA, prevV1)
        cohB = self._motion_coherence(prevP2, curB, prevV2)
        coh = 0.5 * (cohA + cohB)  # [-1,1]

        # score global (mayor mejor)
        return -(w_color * d_color + w_shape * d_shape) + w_motion * coh

    # ------------ utilidades de gating (Anchor-Lock y SA) ------------
    def _derive_near_far_px(
        self,
        A: DetectionLite,
        B: DetectionLite,
        frame_rgb: Optional[np.ndarray],
        near_ratio: float,
        far_ratio: float,
    ) -> Tuple[float, float]:
        if frame_rgb is not None and frame_rgb.size > 0:
            W = float(frame_rgb.shape[1])
            near_px = near_ratio * W
            far_px = far_ratio * W
        else:
            avg_w = 0.5 * (A.bbox.w() + B.bbox.w())
            near_px = max(2.0 * avg_w, 24.0)
            far_px = max(8.0 * avg_w, 96.0)
        return float(near_px), float(far_px)

    def _edge_guard(
        self,
        frame_rgb: Optional[np.ndarray],
        A: DetectionLite,
        B: DetectionLite,
        edge_ratio: float,
    ) -> Tuple[bool, bool, bool]:
        """Devuelve (edge_guard, A_edge, B_edge) si alguna bbox toca zona de borde."""
        if frame_rgb is None or frame_rgb.size == 0:
            return (False, False, False)
        H, W = frame_rgb.shape[:2]
        ex = edge_ratio * W
        ey = edge_ratio * H

        def near_edge(b: BBox) -> bool:
            return (
                (b.x1 <= ex) or (b.x2 >= (W - ex)) or (b.y1 <= ey) or (b.y2 >= (H - ey))
            )

        return (
            near_edge(A.bbox) or near_edge(B.bbox),
            near_edge(A.bbox),
            near_edge(B.bbox),
        )

    def _low_visibility_guard(
        self,
        frame_rgb: Optional[np.ndarray],
        A: DetectionLite,
        B: DetectionLite,
        bins: int,
        min_parts: int,
        min_area_ratio: float,
    ) -> Tuple[bool, int, int, float, float, bool, bool]:
        """
        Devuelve (low_vis_guard, vis_parts_A, vis_parts_B, area_ratio_A, area_ratio_B, lowA, lowB).
        lowX = True si X tiene baja visibilidad por pocas bandas o poco área.
        """
        if frame_rgb is None or frame_rgb.size == 0:
            return (False, 3, 3, 1.0, 1.0, False, False)
        H, W = frame_rgb.shape[:2]
        frame_area = float(W * H)

        def vis_parts(frame: np.ndarray, b: BBox) -> Tuple[int, float]:
            parts = _parts(frame, b)
            count = sum(
                1
                for k in ("torso", "pants", "fine")
                if parts[k] is not None and parts[k].size > 0
            )
            area = max(1.0, b.w() * b.h())
            return count, float(area / frame_area)

        cA, rA = vis_parts(frame_rgb, A.bbox)
        cB, rB = vis_parts(frame_rgb, B.bbox)

        lowA = (cA < min_parts) or (rA < min_area_ratio)
        lowB = (cB < min_parts) or (rB < min_area_ratio)
        return ((lowA or lowB), cA, cB, rA, rB, lowA, lowB)

    # ------------ asignación principal ------------
    def assign(
        self,
        frame_idx: int,
        detA: DetectionLite,
        detB: DetectionLite,
        frame_rgb: Optional[np.ndarray] = None,
        round_black_active: bool = False,
    ) -> IdentityDecision:

        # Reset por inicio de round
        if apply_black_gate(round_black_active):
            self.reset_round()

        # --- Normalización: A = izquierda, B = derecha ---
        if detA.bbox.x1 <= detB.bbox.x1:
            A, B = detA, detB
        else:
            A, B = detB, detA

        # Config efectiva
        fps = int(getattr(self.cfg, "fps", DEFAULTS["fps"]))
        warmup_frames_max = int(
            getattr(self.cfg, "warmup_frames_max", DEFAULTS["warmup_frames_max"])
        )
        min_samples = int(
            getattr(self.cfg, "anchor_min_samples", DEFAULTS["anchor_min_samples"])
        )
        early_iou_max = float(
            getattr(self.cfg, "early_iou_max", DEFAULTS["early_iou_max"])
        )
        bins = int(getattr(self.cfg, "hist_bins", DEFAULTS["hist_bins"]))
        post_warmup_freeze_left = int(
            getattr(
                self.cfg,
                "post_warmup_freeze_frames",
                DEFAULTS["post_warmup_freeze_frames"],
            )
        )

        w_color = float(getattr(self.cfg, "w_color", DEFAULTS["w_color"]))
        w_shape = float(getattr(self.cfg, "w_shape", DEFAULTS["w_shape"]))
        w_motion = float(getattr(self.cfg, "w_motion", DEFAULTS["w_motion"]))
        w_parts = getattr(self.cfg, "w_parts", DEFAULTS["w_parts"])

        iou_freeze = float(getattr(self.cfg, "iou_freeze", DEFAULTS["iou_freeze"]))
        iou_freeze_crit = float(
            getattr(self.cfg, "iou_freeze_critical", DEFAULTS["iou_freeze_critical"])
        )

        gamma_decision = float(
            getattr(self.cfg, "gamma_decision", DEFAULTS["gamma_decision"])
        )
        gamma_recover = float(
            getattr(self.cfg, "gamma_recover", DEFAULTS["gamma_recover"])
        )
        gamma_revert = float(
            getattr(self.cfg, "gamma_revert", DEFAULTS["gamma_revert"])
        )
        reanchor_trigger = int(
            getattr(
                self.cfg, "reanchor_trigger_frames", DEFAULTS["reanchor_trigger_frames"]
            )
        )
        cooldown_frames = int(
            getattr(self.cfg, "cooldown_seconds", DEFAULTS["cooldown_seconds"]) * fps
        )

        gap_deadband = float(
            getattr(self.cfg, "gap_deadband", DEFAULTS["gap_deadband"])
        )
        center_deadband_px = float(
            getattr(self.cfg, "center_deadband_px", DEFAULTS["center_deadband_px"])
        )
        debounce_frames = int(
            getattr(self.cfg, "debounce_frames", DEFAULTS["debounce_frames"])
        )

        ema_alpha = float(getattr(self.cfg, "ema_alpha", DEFAULTS["ema_alpha"]))
        drift_cap = float(getattr(self.cfg, "drift_cap", DEFAULTS["drift_cap"]))

        # Anchor-Lock + SA guards
        near_ratio = float(getattr(self.cfg, "near_ratio", DEFAULTS["near_ratio"]))
        far_ratio = float(getattr(self.cfg, "far_ratio", DEFAULTS["far_ratio"]))
        min_cross_iou = float(
            getattr(self.cfg, "min_cross_iou", DEFAULTS["min_cross_iou"])
        )
        anchor_lock_enabled = bool(
            getattr(self.cfg, "anchor_lock_enabled", DEFAULTS["anchor_lock_enabled"])
        )
        swap_margin_boost = float(
            getattr(self.cfg, "swap_margin_boost", DEFAULTS["swap_margin_boost"])
        )
        debounce_boost = int(
            getattr(self.cfg, "debounce_boost", DEFAULTS["debounce_boost"])
        )

        edge_guard_ratio = float(
            getattr(self.cfg, "edge_guard_ratio", DEFAULTS["edge_guard_ratio"])
        )
        min_parts_visible = int(
            getattr(self.cfg, "min_parts_visible", DEFAULTS["min_parts_visible"])
        )
        min_area_ratio = float(
            getattr(self.cfg, "min_area_ratio", DEFAULTS["min_area_ratio"])
        )
        low_vis_lock_frames = int(
            getattr(self.cfg, "low_vis_lock_frames", DEFAULTS["low_vis_lock_frames"])
        )

        # Both-visible / cross-event
        require_both_vis = bool(
            getattr(
                self.cfg,
                "swap_require_both_visible",
                DEFAULTS["swap_require_both_visible"],
            )
        )
        vis_min_streak = int(
            getattr(self.cfg, "vis_swap_min_streak", DEFAULTS["vis_swap_min_streak"])
        )
        cross_grace_frames = int(
            getattr(self.cfg, "cross_grace_frames", DEFAULTS["cross_grace_frames"])
        )
        require_cross_or_iou = bool(
            getattr(self.cfg, "require_cross_or_iou", DEFAULTS["require_cross_or_iou"])
        )

        # Anchor-Concordance
        require_anchor_agreement = bool(
            getattr(
                self.cfg,
                "require_anchor_agreement",
                DEFAULTS["require_anchor_agreement"],
            )
        )
        anchor_agree_margin = float(
            getattr(self.cfg, "anchor_agree_margin", DEFAULTS["anchor_agree_margin"])
        )
        anchor_disagree_block_margin = float(
            getattr(
                self.cfg,
                "anchor_disagree_block_margin",
                DEFAULTS["anchor_disagree_block_margin"],
            )
        )

        # Predicción (filtros)
        if not self.state.filt_P1.init:
            self.state.filt_P1.init = True
            self.state.filt_P1.cx, self.state.filt_P1.cy = A.bbox.cx(), A.bbox.cy()
            self.state.filt_P1.w, self.state.filt_P1.h = A.bbox.w(), A.bbox.h()
        if not self.state.filt_P2.init:
            self.state.filt_P2.init = True
            self.state.filt_P2.cx, self.state.filt_P2.cy = B.bbox.cx(), B.bbox.cy()
            self.state.filt_P2.w, self.state.filt_P2.h = B.bbox.w(), B.bbox.h()

        ab_predict(self.state.filt_P1)
        ab_predict(self.state.filt_P2)
        prevP1 = pred_bbox(self.state.filt_P1)
        prevP2 = pred_bbox(self.state.filt_P2)
        prevV1 = (
            (self.state.filt_P1.vx, self.state.filt_P1.vy)
            if hasattr(self.state.filt_P1, "vx")
            else (0.0, 0.0)
        )
        prevV2 = (
            (self.state.filt_P2.vx, self.state.filt_P2.vy)
            if hasattr(self.state.filt_P2, "vx")
            else (0.0, 0.0)
        )

        # IOU actual para freeze
        cur_iou = iou(A.bbox, B.bbox)
        frozen = (cur_iou >= iou_freeze) or (cur_iou >= iou_freeze_crit)
        if frozen:
            self._metrics["freezes"] += 1

        # --- Warm-up: P1 = izquierda(A), P2 = derecha(B) (sin swaps) ---
        if (self._warmup_left > 0) or (not self._anchors_built):
            if (
                frame_rgb is not None
                and frame_rgb.size > 0
                and cur_iou <= early_iou_max
            ):
                fA = self._extract_feats(frame_rgb, A.bbox, bins)
                fB = self._extract_feats(frame_rgb, B.bbox, bins)
                self._buf_A.append(fA)
                self._buf_B.append(fB)

            if self._warmup_left > 0:
                self._warmup_left -= 1

            reached_min = (
                len(self._buf_A) >= min_samples and len(self._buf_B) >= min_samples
            )
            reached_cap = self._warmup_left == 0 and frame_idx >= warmup_frames_max

            if (self._warmup_left == 0 and reached_min) or reached_cap:
                if len(self._buf_A) >= 1 and len(self._buf_B) >= 1:
                    rawA = self._aggregate_anchor(self._buf_A)
                    rawB = self._aggregate_anchor(self._buf_B)
                else:
                    rawA = (
                        self._extract_feats(frame_rgb, A.bbox, bins)
                        if frame_rgb is not None
                        else {
                            "torso": [1.0] + [0.0] * (bins * bins - 1),
                            "pants": [1.0] + [0.0] * (bins * bins - 1),
                            "fine": [1.0] + [0.0] * (bins * bins - 1),
                            "shape": _shape_feats(A.bbox),
                            "kps": _kps_simple(A.bbox),
                            "bbox_xyxy": [A.bbox.x1, A.bbox.y1, A.bbox.x2, A.bbox.y2],
                        }
                    )
                    rawB = (
                        self._extract_feats(frame_rgb, B.bbox, bins)
                        if frame_rgb is not None
                        else {
                            "torso": [1.0] + [0.0] * (bins * bins - 1),
                            "pants": [1.0] + [0.0] * (bins * bins - 1),
                            "fine": [1.0] + [0.0] * (bins * bins - 1),
                            "shape": _shape_feats(B.bbox),
                            "kps": _kps_simple(B.bbox),
                            "bbox_xyxy": [B.bbox.x1, B.bbox.y1, B.bbox.x2, B.bbox.y2],
                        }
                    )

                # seed por lado SOLO en el momento de anclar
                self._anchor_P1, self._anchor_P2 = rawA, rawB
                self._sig_P1 = dict(self._anchor_P1)
                self._sig_P2 = dict(self._anchor_P2)
                self._anchors_built = True
                self._post_warmup_freeze_left = post_warmup_freeze_left

                # inicializa signo LR de P1 vs P2 (post-anclaje)
                self._lr_sign = -1  # P1 a la izquierda de P2
                self._cross_grace_left = 0

            assign = {"P1": A, "P2": B}
            self.state.filt_P1 = ab_update(
                self.state.filt_P1, A.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            self.state.filt_P2 = ab_update(
                self.state.filt_P2, B.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            cur_state = 0
            decision = (
                "keep"
                if cur_state == self.state.last_state
                else ("swap" if frame_idx > 0 else "keep")
            )

            self.state.last_state = cur_state
            trace = IdentityTrace(
                frame_idx=frame_idx,
                E0=0.0,
                E1=0.0,
                margin=0.0,
                lambda_used=0.0,
                crossup_detected=False,
                sideprior_active=True,
                freeze_active=frozen,
                degrade_applied=False,
                decision=decision,
            )
            return IdentityDecision(assign=assign, trace=trace)

        # --- Seguimiento normal ---
        decision = "keep"
        cur_state = self.state.last_state
        gap_score = 0.0

        # Extrae feats actuales
        if frame_rgb is not None and frame_rgb.size > 0:
            fA = self._extract_feats(frame_rgb, A.bbox, bins)
            fB = self._extract_feats(frame_rgb, B.bbox, bins)
        else:
            fA = {
                "torso": [1.0] + [0.0] * (bins * bins - 1),
                "pants": [1.0] + [0.0] * (bins * bins - 1),
                "fine": [1.0] + [0.0] * (bins * bins - 1),
                "shape": _shape_feats(A.bbox),
                "kps": _kps_simple(A.bbox),
                "bbox_xyxy": [A.bbox.x1, A.bbox.y1, A.bbox.x2, A.bbox.y2],
            }
            fB = {
                "torso": [1.0] + [0.0] * (bins * bins - 1),
                "pants": [1.0] + [0.0] * (bins * bins - 1),
                "fine": [1.0] + [0.0] * (bins * bins - 1),
                "shape": _shape_feats(B.bbox),
                "kps": _kps_simple(B.bbox),
                "bbox_xyxy": [B.bbox.x1, B.bbox.y1, B.bbox.x2, B.bbox.y2],
            }

        # Guards específicos SA/bordes
        edge_guard, A_edge, B_edge = self._edge_guard(frame_rgb, A, B, edge_guard_ratio)
        low_vis_guard, visA, visB, areaA, areaB, lowA, lowB = (
            self._low_visibility_guard(
                frame_rgb, A, B, bins, min_parts_visible, min_area_ratio
            )
        )

        # Si detectamos baja visibilidad, activamos lock temporal
        if low_vis_guard:
            if self._low_vis_lock_left == 0:
                self._metrics["low_vis_locks"] += 1
            self._low_vis_lock_left = max(self._low_vis_lock_left, low_vis_lock_frames)
            self._metrics["low_vis_frames"] += 1

        # Freeze por encime o por guards
        guard_block = edge_guard or low_vis_guard or (self._low_vis_lock_left > 0)
        if edge_guard:
            self._metrics["edge_guard_frames"] += 1

        # Actualiza rachas de visibilidad (para BOTH-VISIBLE gate)
        # Mapear quién es P1/P2 según estado actual
        if cur_state == 0:
            # P1 <- A, P2 <- B
            P1_low = lowA or A_edge
            P2_low = lowB or B_edge
        else:
            # P1 <- B, P2 <- A
            P1_low = lowB or B_edge
            P2_low = lowA or A_edge

        self._visP1_good_streak = (self._visP1_good_streak + 1) if (not P1_low) else 0
        self._visP2_good_streak = (self._visP2_good_streak + 1) if (not P2_low) else 0

        # Detecta evento de cruce LR (para CROSS-EVENT gate)
        P1_det = B if cur_state == 1 else A
        P2_det = A if cur_state == 1 else B
        sign_now = -1 if (P1_det.bbox.cx() <= P2_det.bbox.cx()) else +1
        near_px, far_px = self._derive_near_far_px(
            A, B, frame_rgb, near_ratio, far_ratio
        )
        if self._lr_sign is None:
            self._lr_sign = sign_now
        else:
            cur_iou_local = cur_iou
            cx_gap = abs(A.bbox.cx() - B.bbox.cx())
            corridor_gate_now = (cx_gap <= near_px) or (cur_iou_local >= min_cross_iou)
            if sign_now != self._lr_sign and corridor_gate_now:
                self._lr_sign = sign_now
                self._cross_grace_left = cross_grace_frames
                self._metrics["cross_events"] += 1
            elif sign_now != self._lr_sign:
                self._lr_sign = sign_now  # actualizamos igual para coherencia
                self._cross_grace_left = max(0, self._cross_grace_left - 1)
            else:
                self._cross_grace_left = max(0, self._cross_grace_left - 1)

        if guard_block or frozen:
            # Mantener asignación y (si aplica) EMA asimétrica
            if cur_state == 0:
                assign = {"P1": A, "P2": B}
                p1_det, p2_det = A, B
                fP1, fP2 = fA, fB
                lowP1, lowP2 = lowA, lowB
            else:
                assign = {"P1": B, "P2": A}
                p1_det, p2_det = B, A
                fP1, fP2 = fB, fA
                lowP1, lowP2 = lowB, lowA

            self.state.filt_P1 = ab_update(
                self.state.filt_P1,
                p1_det.bbox,
                self.cfg.kalman.alpha,
                self.cfg.kalman.beta,
            )
            self.state.filt_P2 = ab_update(
                self.state.filt_P2,
                p2_det.bbox,
                self.cfg.kalman.alpha,
                self.cfg.kalman.beta,
            )

            update_P1 = (
                (not lowP1)
                and (not edge_guard)
                and (self._post_warmup_freeze_left == 0)
                and (self._cooldown_left == 0)
            )
            update_P2 = (
                (not lowP2)
                and (not edge_guard)
                and (self._post_warmup_freeze_left == 0)
                and (self._cooldown_left == 0)
            )
            if self._post_warmup_freeze_left > 0:
                self._post_warmup_freeze_left -= 1

            if self._sig_P1 and self._sig_P2:
                if update_P1:
                    self._sig_P1["torso"] = _ema_update(
                        self._sig_P1["torso"], fP1["torso"], ema_alpha, drift_cap
                    )
                    self._sig_P1["pants"] = _ema_update(
                        self._sig_P1["pants"], fP1["pants"], ema_alpha, drift_cap
                    )
                    self._sig_P1["fine"] = _ema_update(
                        self._sig_P1["fine"], fP1["fine"], ema_alpha, drift_cap
                    )
                    self._sig_P1["shape"] = _ema_update(
                        self._sig_P1["shape"], fP1["shape"], ema_alpha, drift_cap
                    )
                    self._sig_P1["kps"] = _ema_update(
                        self._sig_P1["kps"], fP1["kps"], ema_alpha, drift_cap
                    )
                if update_P2:
                    self._sig_P2["torso"] = _ema_update(
                        self._sig_P2["torso"], fP2["torso"], ema_alpha, drift_cap
                    )
                    self._sig_P2["pants"] = _ema_update(
                        self._sig_P2["pants"], fP2["pants"], ema_alpha, drift_cap
                    )
                    self._sig_P2["fine"] = _ema_update(
                        self._sig_P2["fine"], fP2["fine"], ema_alpha, drift_cap
                    )
                    self._sig_P2["shape"] = _ema_update(
                        self._sig_P2["shape"], fP2["shape"], ema_alpha, drift_cap
                    )
                    self._sig_P2["kps"] = _ema_update(
                        self._sig_P2["kps"], fP2["kps"], ema_alpha, drift_cap
                    )

            if self._low_vis_lock_left > 0:
                self._low_vis_lock_left -= 1
            self._uncertain_streak = 0
            self._want_state_prev = None
            self._want_streak = 0

            trace = IdentityTrace(
                frame_idx=frame_idx,
                E0=0.0,
                E1=0.0,
                margin=0.0,
                lambda_used=0.0,
                crossup_detected=False,
                sideprior_active=False,
                freeze_active=(frozen or edge_guard),
                degrade_applied=True,
                decision="keep",
            )
            self.state.last_state = cur_state
            return IdentityDecision(assign=assign, trace=trace)

        # (si llegamos aquí, no hay guard activo y podemos evaluar swap)
        # Scores de hipótesis (firmas actuales)
        s0 = self._hypothesis_score(
            fA,
            fB,
            self._sig_P1,
            self._sig_P2,
            prevP1,
            prevP2,
            prevV1,
            prevV2,
            w_color,
            w_shape,
            w_motion,
            w_parts,
        )
        s1 = self._hypothesis_score(
            fA,
            fB,
            self._sig_P2,
            self._sig_P1,
            prevP1,
            prevP2,
            prevV1,
            prevV2,
            w_color,
            w_shape,
            w_motion,
            w_parts,
        )
        gap_score = float(s0 - s1)  # >0 favorece (A->P1,B->P2)
        want_state = 0 if gap_score >= 0 else 1

        # Debounce
        if self._want_state_prev is None or want_state != self._want_state_prev:
            self._want_streak = 1
            self._want_state_prev = want_state
        else:
            self._want_streak += 1

        # Distancia y gates geométricos
        cx_gap = abs(A.bbox.cx() - B.bbox.cx())
        near_px, far_px = self._derive_near_far_px(
            A, B, frame_rgb, near_ratio, far_ratio
        )
        in_deadband = (abs(gap_score) < gap_deadband) and (cx_gap < center_deadband_px)
        far_gate = (cx_gap >= far_px) and (cur_iou < min_cross_iou)
        corridor_gate = (cx_gap <= near_px) or (cur_iou >= min_cross_iou)
        swap_eligible = (not far_gate) and corridor_gate

        under_cooldown = self._cooldown_left > 0
        base_strong_enough = (abs(gap_score) >= gamma_decision) and (
            self._want_streak >= debounce_frames
        )
        strong_enough_anchor = abs(gap_score) >= (
            gamma_decision + swap_margin_boost
        ) and self._want_streak >= (debounce_frames + debounce_boost)

        # --------- ANCHOR-CONCORDANCE (cálculo por frame) ----------
        # Score contra anclas
        s0a = self._hypothesis_score(
            fA,
            fB,
            self._anchor_P1,
            self._anchor_P2,
            prevP1,
            prevP2,
            prevV1,
            prevV2,
            w_color,
            w_shape,
            w_motion,
            w_parts,
        )
        s1a = self._hypothesis_score(
            fA,
            fB,
            self._anchor_P2,
            self._anchor_P1,
            prevP1,
            prevP2,
            prevV1,
            prevV2,
            w_color,
            w_shape,
            w_motion,
            w_parts,
        )
        gap_a = float(s0a - s1a)  # >0 favorece (A->P1, B->P2) según ANCLAS
        anchor_want = 0 if gap_a >= 0 else 1
        anchor_agree = anchor_want == want_state
        anchor_agree_ok = anchor_agree and (abs(gap_a) >= anchor_agree_margin)
        anchor_strong_disagree = (not anchor_agree) and (
            abs(gap_a) >= anchor_disagree_block_margin
        )

        # --------- Composición de gates ----------
        can_swap_now = base_strong_enough
        if anchor_lock_enabled and self._anchors_built:
            can_swap_now = swap_eligible and strong_enough_anchor

        # BOTH-VISIBLE gate
        both_vis_ok = (self._visP1_good_streak >= vis_min_streak) and (
            self._visP2_good_streak >= vis_min_streak
        )
        if require_both_vis:
            can_swap_now = can_swap_now and both_vis_ok

        # CROSS-EVENT gate
        cross_ok = (self._cross_grace_left > 0) or (cur_iou >= min_cross_iou)
        if require_cross_or_iou:
            can_swap_now = can_swap_now and cross_ok

        # ANCHOR-CONCORDANCE gate
        if require_anchor_agreement and self._anchors_built:
            can_swap_now = can_swap_now and anchor_agree_ok
            # Si el ancla discrepa con margen alto, bloquear explícitamente
            if anchor_strong_disagree:
                can_swap_now = False

        if (
            (not in_deadband)
            and can_swap_now
            and (not under_cooldown)
            and want_state != self.state.last_state
        ):
            decision = "swap"
            cur_state = want_state
            self._metrics["swaps"] += 1
            self._cooldown_left = max(self._cooldown_left, cooldown_frames)
            self._uncertain_streak = 0
            self._last_switch_idx = frame_idx
            self._want_state_prev = None
            self._want_streak = 0

            # Tras un swap válido, reiniciamos rachas de visibilidad
            self._visP1_good_streak = 0
            self._visP2_good_streak = 0

        else:
            # Si no se autorizó el swap pero la evidencia base era suficiente,
            # y fue por el anchor-gate, registramos métrica.
            if (
                (not in_deadband)
                and base_strong_enough
                and (want_state != self.state.last_state)
            ):
                if (
                    require_anchor_agreement
                    and self._anchors_built
                    and (not anchor_agree_ok or anchor_strong_disagree)
                ):
                    self._metrics["anchor_gate_blocks"] += 1

            if abs(gap_score) >= gamma_decision:
                decision = "keep"
                cur_state = self.state.last_state
                self._uncertain_streak = 0
            else:
                decision = "keep"
                cur_state = self.state.last_state
                self._uncertain_streak += 1
                self._metrics["uncertain_frames"] += 1

        # Recovery hacia anclas (respeta todos los gates, incl. BOTH-VISIBLE y concordancia)
        if self._uncertain_streak >= reanchor_trigger and self._anchors_built:
            need_higher = (frame_idx - self._last_switch_idx) < cooldown_frames
            th = gamma_revert if need_higher else gamma_recover
            # gap_a ya calculado arriba
            want_state_anchor = anchor_want

            # Mantener mismas exigencias (gates + both visible) para revertir
            can_reanchor = True
            if anchor_lock_enabled:
                can_reanchor = can_reanchor and corridor_gate
            if require_both_vis:
                can_reanchor = can_reanchor and both_vis_ok
            if require_cross_or_iou:
                can_reanchor = can_reanchor and (
                    (self._cross_grace_left > 0) or (cur_iou >= min_cross_iou)
                )
            # exigir margen vs ancla
            can_reanchor = can_reanchor and (abs(gap_a) >= (th + swap_margin_boost))

            if (
                can_reanchor
                and (self._cooldown_left == 0)
                and (want_state_anchor != self.state.last_state)
            ):
                decision = "swap"
                cur_state = want_state_anchor
                self._metrics["reanchors"] += 1
                self._cooldown_left = max(self._cooldown_left, cooldown_frames)
                self._last_switch_idx = frame_idx
                self._visP1_good_streak = 0
                self._visP2_good_streak = 0

            self._uncertain_streak = 0
            self._want_state_prev = None
            self._want_streak = 0

        # cooldown tick
        if self._cooldown_left > 0:
            self._cooldown_left -= 1

        # Actualizar filtros y EMA (simétrica fuera de guards/cooldown)
        pause_ema = (self._cooldown_left > 0) or (self._post_warmup_freeze_left > 0)
        if self._post_warmup_freeze_left > 0:
            self._post_warmup_freeze_left -= 1

        if cur_state == 0:
            self.state.filt_P1 = ab_update(
                self.state.filt_P1, A.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            self.state.filt_P2 = ab_update(
                self.state.filt_P2, B.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            assign = {"P1": A, "P2": B}
            if (not pause_ema) and self._sig_P1 and self._sig_P2:
                self._sig_P1["torso"] = _ema_update(
                    self._sig_P1["torso"], fA["torso"], ema_alpha, drift_cap
                )
                self._sig_P1["pants"] = _ema_update(
                    self._sig_P1["pants"], fA["pants"], ema_alpha, drift_cap
                )
                self._sig_P1["fine"] = _ema_update(
                    self._sig_P1["fine"], fA["fine"], ema_alpha, drift_cap
                )
                self._sig_P1["shape"] = _ema_update(
                    self._sig_P1["shape"], fA["shape"], ema_alpha, drift_cap
                )
                self._sig_P1["kps"] = _ema_update(
                    self._sig_P1["kps"], fA["kps"], ema_alpha, drift_cap
                )
                self._sig_P2["torso"] = _ema_update(
                    self._sig_P2["torso"], fB["torso"], ema_alpha, drift_cap
                )
                self._sig_P2["pants"] = _ema_update(
                    self._sig_P2["pants"], fB["pants"], ema_alpha, drift_cap
                )
                self._sig_P2["fine"] = _ema_update(
                    self._sig_P2["fine"], fB["fine"], ema_alpha, drift_cap
                )
                self._sig_P2["shape"] = _ema_update(
                    self._sig_P2["shape"], fB["shape"], ema_alpha, drift_cap
                )
                self._sig_P2["kps"] = _ema_update(
                    self._sig_P2["kps"], fB["kps"], ema_alpha, drift_cap
                )
        else:
            self.state.filt_P1 = ab_update(
                self.state.filt_P1, B.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            self.state.filt_P2 = ab_update(
                self.state.filt_P2, A.bbox, self.cfg.kalman.alpha, self.cfg.kalman.beta
            )
            assign = {"P1": B, "P2": A}
            if (not pause_ema) and self._sig_P1 and self._sig_P2:
                self._sig_P1["torso"] = _ema_update(
                    self._sig_P1["torso"], fB["torso"], ema_alpha, drift_cap
                )
                self._sig_P1["pants"] = _ema_update(
                    self._sig_P1["pants"], fB["pants"], ema_alpha, drift_cap
                )
                self._sig_P1["fine"] = _ema_update(
                    self._sig_P1["fine"], fB["fine"], ema_alpha, drift_cap
                )
                self._sig_P1["shape"] = _ema_update(
                    self._sig_P1["shape"], fB["shape"], ema_alpha, drift_cap
                )
                self._sig_P1["kps"] = _ema_update(
                    self._sig_P1["kps"], fB["kps"], ema_alpha, drift_cap
                )
                self._sig_P2["torso"] = _ema_update(
                    self._sig_P2["torso"], fA["torso"], ema_alpha, drift_cap
                )
                self._sig_P2["pants"] = _ema_update(
                    self._sig_P2["pants"], fA["pants"], ema_alpha, drift_cap
                )
                self._sig_P2["fine"] = _ema_update(
                    self._sig_P2["fine"], fA["fine"], ema_alpha, drift_cap
                )
                self._sig_P2["shape"] = _ema_update(
                    self._sig_P2["shape"], fA["shape"], ema_alpha, drift_cap
                )
                self._sig_P2["kps"] = _ema_update(
                    self._sig_P2["kps"], fA["kps"], ema_alpha, drift_cap
                )

        # Telemetría (margin = |gap_score|; el gate de ancla se puede reflejar en logs/metrics)
        trace = IdentityTrace(
            frame_idx=frame_idx,
            E0=0.0,
            E1=0.0,
            margin=float(abs(gap_score)),
            lambda_used=0.0,
            crossup_detected=False,
            sideprior_active=False,
            freeze_active=False,
            degrade_applied=False,
            decision=decision,
        )
        self.state.last_state = cur_state
        return IdentityDecision(assign=assign, trace=trace)
