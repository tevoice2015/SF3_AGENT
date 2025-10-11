# runtime/main_loop.py
from dataclasses import dataclass
from typing import Tuple, Any, Dict
import time
import cv2
import os

from sf3_agent.runtime.frame_pipeline import HUDProcessor, build_game_state
from sf3_agent.runtime.game_state import (
    TrackingSnapshot,
    DetectionSnapshot,
    ProjectileTrackSnapshot,
)
from sf3_agent import dbg
import inspect

Rect = Tuple[int, int, int, int]


@dataclass
class LoopConfig:
    base_w: int = 384
    base_h: int = 224
    window_substr: str = "Street Fighter III 3rd Strike"
    # Retratos HUD (para paleta/rostro)
    portrait_p1: Rect = (5, 42, 34, 45)
    portrait_p2: Rect = (348, 42, 377, 45)
    # ROIs de HUD
    roi_hp_p1: Rect = (0, 0, 0, 0)
    roi_hp_p2: Rect = (0, 0, 0, 0)
    roi_meter_p1: Rect = (0, 0, 0, 0)
    roi_meter_p2: Rect = (0, 0, 0, 0)
    roi_meter_digit_p1: Rect = (0, 0, 0, 0)
    roi_meter_digit_p2: Rect = (0, 0, 0, 0)
    # HSV/thresholds (para debug renderer)
    hsv_meter_ranges: Any = None
    thresh_meter_fraction: float = 0.10
    # Hit detection
    hit_thresh: float = 1.7
    hit_window: int = 10
    # Debug
    debug: bool = False


def draw_rect(img, r: Rect, color, thick=2):
    x1, y1, x2, y2 = r
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)


def _to_cxcywh(bb):
    if bb is None:
        return None
    if hasattr(bb, "__len__") and len(bb) >= 4:
        x, y, w, h = bb
        return (x + w / 2.0, y + h / 2.0, float(w), float(h))
    return None


def run_loop(
    capture,  # WindowCapture
    *,
    i_am_p1: bool,  # perspectiva de la policy
    detector,  # YOLODetector
    tracker,  # IdentityTracker
    hud_compute: Dict[str, Any],  # {health, meter, stock_ge1}
    hud_stabilizers: Dict[str, Any],  # {'p1': stab, 'p2': stab}
    face_hist_from_roi_bgr,  # callable(roi_bgr)->hist
    policy=None,  # Policy o None
    io=None,  # InputIO o None
    renderer=None,  # DebugRenderer o None
    metrics=None,  # MetricsManager o None
    projectile_tracker=None,  # ProjectileTracker o None
    stop_on_escape: bool = False,
    cfg: LoopConfig = LoopConfig(),
):
    base_w, base_h = cfg.base_w, cfg.base_h

    hud_processor = HUDProcessor(cfg, hud_compute, hud_stabilizers)

    _frame_idx = 0
    _dbg_rate = int(os.environ.get("SF3_DEBUG_RATE", "15") or 15)

    # Clases que se consideran proyectiles (nombre y/o id numÃ©rico como string)
    proj_classes = set(
        s.strip().lower()
        for s in os.environ.get("SF3_PROJECTILE_CLASSES", "projectile,1").split(",")
        if s.strip()
    )

    # Flags/ayudas de debug por consola (con flush)
    dbg_verbose = os.environ.get("SF3_DEBUG_VERBOSE", "0") == "1"
    dbg_every = int(os.environ.get("SF3_DEBUG_RATE", "15") or 15)
    dbg_force = os.environ.get("SF3_DEBUG_FORCE", "0") == "1"

    esc_watch_enabled = False
    _esc_was_down = False
    _user32 = None
    if stop_on_escape:
        try:
            import ctypes

            _user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            esc_watch_enabled = True
        except Exception:
            esc_watch_enabled = False

    while True:
        _frame_idx += 1
        # sincroniza Ã­ndice de frame con el logger unificado
        if esc_watch_enabled and _user32 is not None:
            esc_is_down = bool(_user32.GetAsyncKeyState(0x1B) & 0x8000)
            if esc_is_down and not _esc_was_down:
                dbg.info("loop.stop", reason="esc_pressed")
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
                return
            _esc_was_down = esc_is_down

        # ---- Captura
        frame, w, h = capture.grab_client()
        if (w, h) != (base_w, base_h):
            vis = cv2.resize(
                frame, (base_w, base_h), interpolation=cv2.INTER_NEAREST
            ).copy()
            if cfg.debug:
                warn = f"CLIENTE {w}x{h} != {base_w}x{base_h}. Ajusta FBNeo a 1x sin bordes."
                cv2.putText(
                    vis,
                    warn,
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1,
                    cv2.LINE_AA,
                )
        else:
            vis = frame.copy()

        # ---- HUD: retratos â†’ paleta de rostro
        x1, y1, x2, y2 = cfg.portrait_p1
        face_p1_hist = face_hist_from_roi_bgr(vis[y1:y2, x1:x2])
        x1, y1, x2, y2 = cfg.portrait_p2
        face_p2_hist = face_hist_from_roi_bgr(vis[y1:y2, x1:x2])

        now_t = time.time()
        hud_result = hud_processor.process(vis, now_t)
        hud_snapshot = hud_result.hud_snapshot
        hp_p1 = hud_snapshot.hp_p1
        hp_p2 = hud_snapshot.hp_p2
        meter_p1 = hud_snapshot.meter_p1
        meter_p2 = hud_snapshot.meter_p2
        # meter_p1_raw = hud_snapshot.meter_raw_p1
        # meter_p2_raw = hud_snapshot.meter_raw_p2
        stock_ge1_p1 = hud_snapshot.stock_ge1_p1
        stock_ge1_p2 = hud_snapshot.stock_ge1_p2
        hp_drop_p1 = hud_snapshot.hp_drop_p1
        hp_drop_p2 = hud_snapshot.hp_drop_p2
        mtr_gain_p1 = hud_snapshot.meter_gain_p1
        mtr_gain_p2 = hud_snapshot.meter_gain_p2
        # recent_hit_on_p1 = hud_snapshot.recent_hit_on_p1
        # recent_hit_on_p2 = hud_snapshot.recent_hit_on_p2

        # roi_hp1 = hud_result.roi_hp_p1
        # roi_hp2 = hud_result.roi_hp_p2
        roi_m1 = hud_result.roi_meter_p1
        roi_m2 = hud_result.roi_meter_p2
        # roi_d1 = hud_result.roi_digit_p1
        # roi_d2 = hud_result.roi_digit_p2

        # ---- DetecciÃ³n (jugadores + proyectiles)
        dets = detector.detect(vis)  # compat: top-2 no-proyectiles
        try:
            dets_all = detector.detect_all(vis)
        except Exception:
            dets_all = []

        # --- Debug clases/dets
        if (
            dbg_verbose
            or dbg_force
            or (
                _frame_idx % max(1, dbg_every) == 0
                and os.environ.get("SF3_DEBUG_CLASSES", "0") == "1"
            )
        ):
            try:
                classes_seen = {}
                for d in dets_all:
                    k = str(d.get("cls", "")).lower()
                    classes_seen[k] = classes_seen.get(k, 0) + 1
                dbg.cat("classes").log(
                    {
                        "frame": _frame_idx,
                        "classes": classes_seen,
                        "filter": sorted(list(proj_classes)),
                    }
                )
                dbg.cat("classes").debug(
                    {
                        "top3": [
                            {k: d.get(k) for k in ("cls", "cls_id", "conf", "bb")}
                            for d in dets_all[:3]
                        ]
                    }
                )
            except Exception as _e:
                dbg.warn("classes: print error", err=str(_e))

        # Filtrar proyectiles por nombre o id
        proj_dets = [
            (d["bb"], d["conf"])
            for d in dets_all
            if str(d.get("cls", "")).lower() in proj_classes
            or str(d.get("cls_id", "")) in proj_classes
        ]

        # ---- Tracking de jugadores
        t0 = time.time()
        p1bb, p2bb, inited = tracker.update(vis, dets, face_p1_hist, face_p2_hist)
        t_track_ms = (time.time() - t0) * 1000.0
        identity_trace = getattr(tracker, "last_trace", {}) or {}
        identity_decision = identity_trace.get("decision")
        identity_confidence = identity_trace.get("identity_confidence")
        identity_gap = identity_trace.get("gap_h0")
        identity_uncertain = identity_trace.get("uncertain_streak")
        identity_freeze = identity_trace.get("freeze")
        identity_switch_count = identity_trace.get("switch_count")
        identity_cooldown = identity_trace.get("cooldown_remaining")
        identity_time_since_switch = identity_trace.get("time_since_last_switch")

        # ---- Tracking de proyectiles
        projectiles = (
            projectile_tracker.update(proj_dets)
            if projectile_tracker is not None
            else []
        )

        # Debug de proyectiles
        if (
            dbg_verbose
            or dbg_force
            or (
                _frame_idx % max(1, dbg_every) == 0
                and os.environ.get("SF3_DEBUG_PROJECTILES", "0") == "1"
            )
        ):
            dbg.cat("projectiles").log(
                {
                    "len": len(proj_dets),
                    "tracks": len(projectiles),
                    "sample": proj_dets[:3],
                }
            )

        # AÃ±adir proyectiles a telemetrÃ­a
        # ---- Immutable GameState snapshot ----
        tracker_ready = False
        if hasattr(tracker, "ready_for_policy"):
            try:
                tracker_ready = bool(tracker.ready_for_policy())
            except Exception:
                tracker_ready = False
        projectile_snapshots = tuple(
            ProjectileTrackSnapshot.from_runtime(t) for t in (projectiles or [])
        )
        identity_extras: Dict[str, Any] = {}
        if identity_trace:
            for key, value in {
                "id_decision": identity_decision,
                "id_gap_h0": identity_gap,
                "id_swap_gap": identity_trace.get("swap_gap"),
                "id_score_h0": identity_trace.get("score_h0"),
                "id_score_h1": identity_trace.get("score_h1"),
                "id_uncertain_streak": identity_uncertain,
                "id_freeze": identity_freeze,
                "id_switch_count": identity_switch_count,
                "id_cooldown_remaining": identity_cooldown,
                "id_time_since_last_switch": identity_time_since_switch,
                "id_pair_iou": identity_trace.get("pair_iou"),
                "id_anchors_ready": identity_trace.get("anchors_ready"),
                "id_confidence": identity_confidence,
            }.items():
                if value is not None:
                    identity_extras[key] = value
        tracking_snapshot = TrackingSnapshot(
            bbox_p1=p1bb,
            bbox_p2=p2bb,
            cxcywh_p1=_to_cxcywh(p1bb),
            cxcywh_p2=_to_cxcywh(p2bb),
            inited=bool(inited),
            ready=tracker_ready,
            palette_locked=bool(getattr(tracker, "palette_locked", False)),
            facing_right=None,
            identity_decision=identity_decision,
            identity_confidence=identity_confidence,
            identity_gap=identity_gap,
            identity_uncertain_streak=(
                int(identity_uncertain) if identity_uncertain is not None else None
            ),
            identity_freeze=(
                bool(identity_freeze) if identity_freeze is not None else None
            ),
            identity_switch_count=(
                int(identity_switch_count)
                if identity_switch_count is not None
                else None
            ),
            identity_cooldown_remaining=identity_cooldown,
            identity_time_since_switch=identity_time_since_switch,
        )
        detection_snapshot = DetectionSnapshot(
            fighters=tuple(dets or []),
            all_objects=tuple(dets_all or []),
            projectile_candidates=tuple(proj_dets or []),
            projectile_tracks=projectile_snapshots,
            projectile_classes=frozenset(proj_classes),
        )
        state = build_game_state(
            frame_index=_frame_idx,
            timestamp=now_t,
            base_size=(base_w, base_h),
            cfg=cfg,
            hud_result=hud_result,
            tracking_snapshot=tracking_snapshot,
            detection_snapshot=detection_snapshot,
            extras=identity_extras if identity_extras else None,
        )
        if io is not None:
            setattr(io, "game_state", state)
        # ---- Policy step
        if (
            policy is not None
            and state.tracking.inited
            and state.tracking.palette_locked
        ):
            if i_am_p1:
                me, opp = state.tracking.cxcywh_p1, state.tracking.cxcywh_p2
            else:
                me, opp = state.tracking.cxcywh_p2, state.tracking.cxcywh_p1
            dbg.cat("policy").log(
                {
                    "frame": _frame_idx,
                    "me": state.tracking.bbox_p1 if i_am_p1 else state.tracking.bbox_p2,
                    "opp": (
                        state.tracking.bbox_p2 if i_am_p1 else state.tracking.bbox_p1
                    ),
                }
            )
            try:
                sig = inspect.signature(policy.step)
                if len(sig.parameters) >= 4:
                    policy.step(me, opp, state)
                else:
                    policy.step(me, opp)
                dbg.cat("policy").debug({"step": "called"})
            except TypeError:
                try:
                    policy.step(me, opp)
                    dbg.cat("policy").debug({"step": "called-2args"})
                except Exception as e2:
                    dbg.error("policy.step exception", err=str(e2))
            except Exception as e:
                dbg.error("policy.step exception", err=str(e))
        # ---- MÃ©tricas (cada SF3_DEBUG_RATE frames)
        if metrics is not None and (_frame_idx % max(1, _dbg_rate) == 0):
            try:
                metrics.log_frame(state.telemetry)
                metrics.maybe_flush()
            except Exception:
                pass

        # ---- Render debug
        if renderer is not None and cfg.debug:
            renderer.draw(
                vis=vis,
                lock=(
                    1.0
                    if (
                        (
                            getattr(tracker, "ready_for_policy", None)
                            and tracker.ready_for_policy()
                        )
                        or (p1bb and p2bb)
                    )
                    else 0.0
                ),
                cfg=cfg,
                hp_p1=hp_p1,
                hp_p2=hp_p2,
                hp_drop_p1=hp_drop_p1,
                hp_drop_p2=hp_drop_p2,
                meter_p1=meter_p1,
                meter_p2=meter_p2,
                mtr_gain_p1=mtr_gain_p1,
                mtr_gain_p2=mtr_gain_p2,
                stock_ge1_p1=stock_ge1_p1,
                stock_ge1_p2=stock_ge1_p2,
                roi_m1=roi_m1,
                roi_m2=roi_m2,
                dets=dets,
                p1bb=p1bb,
                p2bb=p2bb,
                projectiles=projectiles,
                t_track_ms=t_track_ms,
            )
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                cv2.destroyAllWindows()
                return
