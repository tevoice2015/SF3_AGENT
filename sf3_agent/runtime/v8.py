# runtime/v8.py
import argparse
import time
import os
import numpy as np
from collections import deque

from sf3_agent.runtime.vision_provider import WindowCapture, YOLODetector
from sf3_agent.runtime.tracker import IdentityTracker, hs_hist_from_roi_bgr
from sf3_agent.runtime.projectile_tracker import ProjectileTracker
from sf3_agent.runtime.main_loop import LoopConfig, run_loop
from sf3_agent.runtime.renderer_debug import DebugRenderer
from sf3_agent.runtime.input_io import InputIO
from sf3_agent.policy import get_policy
from sf3_agent.common.metrics import MetricsManager
from sf3_agent import dbg

# HUD parsers/constantes
from sf3_agent.runtime.hud_parser import (
    ROI_HP_P1,
    ROI_HP_P2,
    ROI_METER_P1,
    ROI_METER_P2,
    ROI_METER_DIGIT_P1,
    ROI_METER_DIGIT_P2,
    compute_health_from_roi,
    compute_meter_from_roi,
    meter_stock_ge1_from_digit_hybrid,
    HSV_METER_RANGES,
    THRESH_METER_FRACTION,
)


class LocalMeterStabilizer:
    """Estabilizador local del meter, retrocompatible con firmas previas."""

    def __init__(self, window=7, blank_grace=6, min_cols_frac=0.06):
        self.hist = deque(maxlen=window)
        self.last_valid = 0.0
        self.blank = 0
        self.blank_grace = blank_grace
        self.min_cols_frac = min_cols_frac

    def update(self, value, presence):
        onpx, cols_full, w = presence
        min_cols = max(3, int(self.min_cols_frac * max(1, w)))
        if cols_full < min_cols:
            self.blank += 1
            if self.blank <= self.blank_grace:
                return self.last_valid
            self.last_valid = max(0.0, self.last_valid - 5.0)
            return self.last_valid
        self.blank = 0
        self.hist.append(float(value))
        sm = float(np.median(self.hist))
        if sm > 96.0 and self.last_valid > 90.0:
            sm = 100.0
        if sm < 2.0 and self.last_valid < 4.0:
            sm = 0.0
        self.last_valid = sm
        return sm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--iam",
        choices=["P1", "P2"],
        required=True,
        help="Perspectiva de la policy (quién soy)",
    )
    ap.add_argument("--model", type=str, required=True, help="Ruta del .pt de YOLO")
    ap.add_argument("--conf", type=float, default=0.25, help="Confianza mínima YOLO")
    ap.add_argument(
        "--device", type=str, default=None, help="Dispositivo YOLO (cpu/cuda:0, etc.)"
    )
    ap.add_argument(
        "--debug", action="store_true", help="Mostrar overlays y panel de debug"
    )
    ap.add_argument("--play", action="store_true", help="Enviar inputs al juego")
    # 'backend' se conserva por compat CLI, pero se ignora (InputIO actual es pydirectinput-only)
    ap.add_argument(
        "--backend",
        choices=["pydirectinput", "sendinput"],
        default="pydirectinput",
        help="(Ignorado) Backend de InputIO",
    )
    ap.add_argument(
        "--interstep-ms", type=int, default=20, help="Delay entre sub-steps de acciones"
    )
    ap.add_argument(
        "--cooldown-ms", type=int, default=90, help="Cooldown para la policy scripted"
    )
    ap.add_argument(
        "--window-substr",
        type=str,
        default="Street Fighter III 3rd Strike",
        help="Substring del titulo de la ventana del juego",
    )
    ap.add_argument(
        "--policy",
        choices=["scripted", "ml", "scripted_mod"],
        default="scripted",
        help="Selecciona policy",
    )
    ap.add_argument(
        "--hit-thresh",
        type=float,
        default=1.7,
        help="Umbral de HP drop para recent_hit",
    )
    ap.add_argument(
        "--hit-window",
        type=int,
        default=10,
        help="Ventana (frames) para drop/gain recientes",
    )
    args = ap.parse_args()

    if args.debug:
        dbg.enabled = True
        dbg.verbose = True
    elif os.environ.get("SF3_DEBUG_FORCE", "0") != "1":
        dbg.verbose = False

    # Consejo para ver prints en vivo (evita buffering)
    if os.environ.get("SF3_DEBUG_TIPS", "1") == "1":
        dbg.info(
            "tips",
            hint="set PYTHONUNBUFFERED=1 y usar python -u -m sf3_agent.runtime.v8 ...",
        )

    metrics = MetricsManager(app="sf3-v8", run_id=time.strftime("%Y%m%d-%H%M%S"))

    window_substr = (args.window_substr or "Street Fighter III 3rd Strike").strip()
    if not window_substr:
        window_substr = "Street Fighter III 3rd Strike"
    cfg = LoopConfig(
        base_w=384,
        base_h=224,
        window_substr=window_substr,
        portrait_p1=(5, 42, 34, 45),
        portrait_p2=(348, 42, 377, 45),
        roi_hp_p1=ROI_HP_P1,
        roi_hp_p2=ROI_HP_P2,
        roi_meter_p1=ROI_METER_P1,
        roi_meter_p2=ROI_METER_P2,
        roi_meter_digit_p1=ROI_METER_DIGIT_P1,
        roi_meter_digit_p2=ROI_METER_DIGIT_P2,
        hsv_meter_ranges=HSV_METER_RANGES,
        thresh_meter_fraction=THRESH_METER_FRACTION,
        hit_thresh=args.hit_thresh,
        hit_window=args.hit_window,
        debug=args.debug,
    )

    # Dependencias
    wc = WindowCapture(cfg.window_substr)
    detector = YOLODetector(args.model, conf=args.conf, device=args.device)
    try:
        dbg.info("model.names", names=detector.class_names)
    except Exception:
        dbg.warn("no se pudo imprimir model.names")
    tracker = IdentityTracker()
    proj_tracker = ProjectileTracker()

    # IO + policy
    if args.play:
        # NO pasamos 'backend' al constructor: InputIO actual no lo acepta.
        io = InputIO(
            default_inter_step_ms=args.interstep_ms,
            window_keywords=[cfg.window_substr],
        )
        if not io.focus_window():
            dbg.warn("window.focus_failed", substr=cfg.window_substr)
        io.enable_frame_clock(fps=59.94)
        io.set_atomic_default(True, 1, 0)
        policy = get_policy(
            args.policy,
            io,
            cooldown_ms=args.cooldown_ms,
            i_am_p1=(args.iam.upper() == "P1"),
        )
        dbg.info("policy.selected", selected=args.policy, cls=policy.__class__.__name__)
    else:
        io = None
        policy = None

    hud_compute = {
        "health": compute_health_from_roi,
        "meter": compute_meter_from_roi,
        "stock_ge1": meter_stock_ge1_from_digit_hybrid,
    }
    hud_stabilizers = {
        "p1": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
        "p2": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
    }
    renderer = (
        DebugRenderer(HSV_METER_RANGES, THRESH_METER_FRACTION) if args.debug else None
    )

    try:
        run_loop(
            capture=wc,
            i_am_p1=(args.iam.upper() == "P1"),
            detector=detector,
            tracker=tracker,
            hud_compute=hud_compute,
            hud_stabilizers=hud_stabilizers,
            face_hist_from_roi_bgr=hs_hist_from_roi_bgr,
            policy=policy,
            io=io,
            renderer=renderer,
            metrics=metrics,
            projectile_tracker=proj_tracker,
            cfg=cfg,
        )
    finally:
        try:
            metrics.dump()
        except Exception:
            pass


if __name__ == "__main__":
    main()
