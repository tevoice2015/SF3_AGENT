# runtime/main_loop.py
from dataclasses import dataclass
from typing import Tuple, Any, Dict
import time
import numpy as np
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
    # -- Identity verifier state --
    _verif_last_ts = 0.0
    _verif_bad_streak = 0
    _last_p1bb = None
    _last_p2bb = None
    _last_p1bb_ts = 0.0
    _last_p2bb_ts = 0.0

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
        meter_p1_raw = hud_snapshot.meter_raw_p1
        meter_p2_raw = hud_snapshot.meter_raw_p2
        stock_ge1_p1 = hud_snapshot.stock_ge1_p1
        stock_ge1_p2 = hud_snapshot.stock_ge1_p2
        hp_drop_p1 = hud_snapshot.hp_drop_p1
        hp_drop_p2 = hud_snapshot.hp_drop_p2
        mtr_gain_p1 = hud_snapshot.meter_gain_p1
        mtr_gain_p2 = hud_snapshot.meter_gain_p2
        recent_hit_on_p1 = hud_snapshot.recent_hit_on_p1
        recent_hit_on_p2 = hud_snapshot.recent_hit_on_p2

        roi_hp1 = hud_result.roi_hp_p1
        roi_hp2 = hud_result.roi_hp_p2
        roi_m1 = hud_result.roi_meter_p1
        roi_m2 = hud_result.roi_meter_p2
        roi_d1 = hud_result.roi_digit_p1
        roi_d2 = hud_result.roi_digit_p2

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
        # ---- Body-similarity identity calibration (no portraits) ----
        try:

            def _hs_hist_from_bb(bb):
                if bb is None or (hasattr(bb, "__len__") and len(bb) < 4):
                    return None
                x, y, w, h = bb
                xi = int(x + 0.12 * w)
                yi = int(y + 0.28 * h)
                wi = max(1, int(0.76 * w))
                hi = max(1, int(0.44 * h))
                roi = vis[yi : yi + hi, xi : xi + wi]
                if roi.size == 0:
                    return None
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                m = (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 45)
                mask = m.astype(np.uint8) * 255
                hist = cv2.calcHist([hsv], [0, 1], mask, [24, 24], [0, 180, 0, 256])
                hist = hist.astype("float32")
                hist /= hist.sum() + 1e-6
                return hist

            def _sim(h1, h2):
                if h1 is None or h2 is None:
                    return 0.0
                return 1.0 - float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))

            anchor_me = getattr(tracker, "anchor_me", None)
            anchor_opp = getattr(tracker, "anchor_opp", None)
            if anchor_me is None:
                anchor_me = getattr(
                    tracker, "anchor_p1" if i_am_p1 else "anchor_p2", None
                )
            if anchor_opp is None:
                anchor_opp = getattr(
                    tracker, "anchor_p2" if i_am_p1 else "anchor_p1", None
                )
            palette_locked = bool(getattr(tracker, "palette_locked", False))
            early = (_frame_idx < 120) or (not palette_locked)
            if (p1bb is not None) and (p2bb is not None):
                h_p1 = _hs_hist_from_bb(p1bb)
                h_p2 = _hs_hist_from_bb(p2bb)
                if early and (anchor_me is None or anchor_opp is None):
                    if i_am_p1:
                        if anchor_me is None:
                            anchor_me = h_p1
                        if anchor_opp is None:
                            anchor_opp = h_p2
                    else:
                        if anchor_me is None:
                            anchor_me = h_p2
                        if anchor_opp is None:
                            anchor_opp = h_p1
                    if hasattr(tracker, "anchor_me"):
                        tracker.anchor_me = anchor_me
                    if hasattr(tracker, "anchor_opp"):
                        tracker.anchor_opp = anchor_opp
                if (
                    anchor_me is not None
                    and anchor_opp is not None
                    and h_p1 is not None
                    and h_p2 is not None
                ):
                    s_dir = _sim(h_p1, anchor_me) + _sim(h_p2, anchor_opp)
                    s_crs = _sim(h_p1, anchor_opp) + _sim(h_p2, anchor_me)
                    margin = 0.04
                    want_swap = early and (s_crs > (s_dir + margin))
                    if want_swap:
                        p1bb, p2bb = p2bb, p1bb
                        try:
                            if hasattr(tracker, "palette_locked"):
                                tracker.palette_locked = False
                            if hasattr(tracker, "_last_reinit_ts"):
                                tracker._last_reinit_ts = 0.0
                            tracker.set_perspective(i_am_p1)
                            dbg.warn(
                                "id.bodycalib.swap",
                                s_dir=float(s_dir),
                                s_crs=float(s_crs),
                            )
                        except Exception:
                            pass
                    else:
                        alpha = 0.08

                        def _ema(dst, src):
                            if dst is None or src is None:
                                return src
                            return (1.0 - alpha) * dst + alpha * src

                        if i_am_p1:
                            if hasattr(tracker, "anchor_me"):
                                tracker.anchor_me = _ema(anchor_me, h_p1)
                            if hasattr(tracker, "anchor_opp"):
                                tracker.anchor_opp = _ema(anchor_opp, h_p2)
                        else:
                            if hasattr(tracker, "anchor_me"):
                                tracker.anchor_me = _ema(anchor_me, h_p2)
                            if hasattr(tracker, "anchor_opp"):
                                tracker.anchor_opp = _ema(anchor_opp, h_p1)
        except Exception as _e:
            dbg.warn("id.bodycalib.error", err=str(_e))

        # ---- 0.5s body-only identity verifier (fast) ----
        try:
            if "_verif_last_ts" not in locals():
                _verif_last_ts = 0.0
                _verif_bad_streak = 0
            now_ts = time.time()
            if (now_ts - _verif_last_ts) >= 0.5:
                _verif_last_ts = now_ts
                # Update last-valid cache
                if p1bb is not None:
                    _last_p1bb, _last_p1bb_ts = p1bb, now_ts
                if p2bb is not None:
                    _last_p2bb, _last_p2bb_ts = p2bb, now_ts
                # Backfill if fresh
                if (
                    (p1bb is None)
                    and (_last_p1bb is not None)
                    and ((now_ts - _last_p1bb_ts) <= 0.10)
                ):
                    p1bb = _last_p1bb
                if (
                    (p2bb is None)
                    and (_last_p2bb is not None)
                    and ((now_ts - _last_p2bb_ts) <= 0.10)
                ):
                    p2bb = _last_p2bb
                # Soft reinit if missing >=1s
                if (p1bb is None and (now_ts - _last_p1bb_ts) >= 1.0) or (
                    p2bb is None and (now_ts - _last_p2bb_ts) >= 1.0
                ):
                    try:
                        if hasattr(tracker, "palette_locked"):
                            tracker.palette_locked = False
                        if hasattr(tracker, "_last_reinit_ts"):
                            tracker._last_reinit_ts = 0.0
                        tracker.set_perspective(i_am_p1)
                        dbg.warn("id.bodyverifier.softreinit.missing_bb")
                    except Exception:
                        pass
                    continue
                if (p1bb is None) or (p2bb is None):
                    continue
                _verif_last_ts = now_ts

                def _hs_hist_from_bb(bb):
                    if bb is None or (hasattr(bb, "__len__") and len(bb) < 4):
                        return None
                    x, y, w, h = bb
                    xi = int(x + 0.12 * w)
                    yi = int(y + 0.28 * h)
                    wi = max(1, int(0.76 * w))
                    hi = max(1, int(0.44 * h))
                    roi = vis[yi : yi + hi, xi : xi + wi]
                    if roi.size == 0:
                        return None
                    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    m = (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 45)
                    mask = m.astype(np.uint8) * 255
                    hist = cv2.calcHist([hsv], [0, 1], mask, [24, 24], [0, 180, 0, 256])
                    hist = hist.astype("float32")
                    hist /= hist.sum() + 1e-6
                    return hist

                def _sim(h1, h2):
                    if h1 is None or h2 is None:
                        return 0.0
                    return 1.0 - float(
                        cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
                    )

                anchor_me = getattr(tracker, "anchor_me", None)
                if anchor_me is None:
                    anchor_me = getattr(
                        tracker, "anchor_p1" if i_am_p1 else "anchor_p2", None
                    )
                anchor_opp = getattr(tracker, "anchor_opp", None)
                if anchor_opp is None:
                    anchor_opp = getattr(
                        tracker, "anchor_p2" if i_am_p1 else "anchor_p1", None
                    )
                h_p1 = _hs_hist_from_bb(p1bb)
                h_p2 = _hs_hist_from_bb(p2bb)
                margin = 0.04
                if (
                    anchor_me is not None
                    and anchor_opp is not None
                    and h_p1 is not None
                    and h_p2 is not None
                ):
                    s_dir = _sim(h_p1, anchor_me) + _sim(h_p2, anchor_opp)
                    s_crs = _sim(h_p1, anchor_opp) + _sim(h_p2, anchor_me)
                    mismatch = s_crs > (s_dir + margin)
                    strong_mismatch = s_crs > (s_dir + 0.10)
                    _verif_bad_streak = (_verif_bad_streak + 1) if mismatch else 0
                    if strong_mismatch or (_verif_bad_streak >= 1):
                        _verif_bad_streak = 0
                        p1bb, p2bb = p2bb, p1bb
                        try:
                            if hasattr(tracker, "palette_locked"):
                                tracker.palette_locked = False
                            if hasattr(tracker, "_last_reinit_ts"):
                                tracker._last_reinit_ts = 0.0
                            tracker.set_perspective(i_am_p1)
                            dbg.warn(
                                "id.bodyverifier.swap",
                                s_dir=float(s_dir),
                                s_crs=float(s_crs),
                            )
                        except Exception:
                            pass
        except Exception as _e:
            dbg.warn("id.bodyverifier.error", err=str(_e))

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
        tracking_snapshot = TrackingSnapshot(
            bbox_p1=p1bb,
            bbox_p2=p2bb,
            cxcywh_p1=_to_cxcywh(p1bb),
            cxcywh_p2=_to_cxcywh(p2bb),
            inited=bool(inited),
            ready=tracker_ready,
            palette_locked=bool(getattr(tracker, "palette_locked", False)),
            facing_right=None,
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
