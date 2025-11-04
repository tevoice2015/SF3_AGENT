# runtime/v8.py
import argparse
import time
import os

from sf3_agent.runtime.detector.registry import build_detector_backend
from sf3_agent.runtime.main_loop import LoopConfig, run_loop
from sf3_agent.runtime.input_io import InputIO
from sf3_agent.runtime.settings.loader import load_settings
from sf3_agent.runtime.di import build_all
from sf3_agent.runtime.policy_factory import (
    build_policy_backend,
    PolicyConfigOverrides,
)
from sf3_agent.runtime.vision_provider_legacy_adapter import (
    LegacyVisionProviderAdapter,
)
from sf3_agent.runtime.tracking import hs_hist_from_roi_bgr
from sf3_agent.common.metrics import MetricsManager
from sf3_agent import dbg

# HUD parsers/constantes
from sf3_agent.runtime.hud_utils import LocalMeterStabilizer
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
from sf3_agent.runtime.rounds import RoundGateConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--profile",
        choices=["dev", "bench", "bench_debug", "prod"],
        default=None,
        help="Perfil de configuración YAML",
    )
    ap.add_argument(
        "--set",
        dest="sets",
        action="append",
        help="Override puntual clave=valor (puede repetirse)",
    )
    ap.add_argument(
        "--iam",
        choices=["P1", "P2"],
        required=True,
        help="Perspectiva de la policy (quién soy)",
    )
    ap.add_argument(
        "--window-substr",
        type=str,
        default=None,
        help="Sobrescribe el substring de la ventana objetivo",
    )
    ap.add_argument(
        "--model",
        type=str,
        required=False,
        default=None,
        help="Ruta del .pt de YOLO (fallback a settings)",
    )
    ap.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confianza mínima YOLO (fallback a settings)",
    )
    ap.add_argument(
        "--device", type=str, default=None, help="Dispositivo YOLO (cpu/cuda:0, etc.)"
    )
    ap.add_argument(
        "--debug", action="store_true", help="Mostrar overlays y panel de debug"
    )
    ap.add_argument("--play", action="store_true", help="Enviar inputs al juego")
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
        "--policy",
        choices=["scripted", "ml", "scripted_mod"],
        default=None,
        help="Selecciona backend de policy (scripted|ml); fallback a settings",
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
    ap.add_argument(
        "--det-backend",
        choices=["mock", "yolov8"],
        default=None,
        help="Backend de detección (fallback a settings)",
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Tamaño cuadrado de inferencia del detector (fallback a settings)",
    )
    ap.add_argument(
        "--iou",
        type=float,
        default=None,
        help="Umbral IoU para NMS del detector (fallback a settings)",
    )
    ap.add_argument(
        "--max-det",
        type=int,
        default=None,
        help="Límite máximo de detecciones (fallback a settings)",
    )
    ap.add_argument(
        "--half",
        action="store_true",
        help="Usar FP16 (solo cuando device es CUDA)",
    )

    args = ap.parse_args()

    settings = load_settings(profile=args.profile, cli_sets=args.sets)
    components = build_all(settings)
    catalog_name = (settings.policy.catalog_name or "").strip().upper()
    base_kind = settings.policy.kind or "scripted"
    base_cooldown = getattr(settings.policy, "cooldown_ms", args.cooldown_ms)
    desired_i_am_p1 = args.iam.upper() == "P1"
    overrides = PolicyConfigOverrides(
        kind=args.policy if args.policy else None,
        cooldown_ms=args.cooldown_ms,
        i_am_p1=desired_i_am_p1,
    )
    policy_backend = None
    controller_adapter = None
    io_backend = None

    debug_flag = bool(
        args.debug or (settings.renderer.enabled and settings.renderer.mode != "none")
    )
    dbg.info(
        "debug.flags",
        debug_flag=debug_flag,
        renderer_enabled=settings.renderer.enabled,
        renderer_mode=settings.renderer.mode,
    )

    if debug_flag:
        dbg.enabled = True
        dbg.verbose = True
    elif os.environ.get("SF3_DEBUG_FORCE", "0") != "1":
        dbg.verbose = False

    if os.environ.get("SF3_DEBUG_TIPS", "1") == "1":
        dbg.info(
            "tips",
            hint="set PYTHONUNBUFFERED=1 y usar python -u -m sf3_agent.runtime.v8 ...",
        )

    metrics = components.get("telemetry")
    if metrics is None and settings.telemetry.enabled:
        metrics = MetricsManager(app="sf3-v8", run_id=time.strftime("%Y%m%d-%H%M%S"))

    window_title = args.window_substr or settings.video.target_window_title
    window_substr = (window_title or "Street Fighter III 3rd Strike").strip()
    if not window_substr:
        window_substr = "Street Fighter III 3rd Strike"

    hud_bundle = components.get("hud") or {}
    hud_config = hud_bundle.get("config") or {}

    raw_pipeline_log = getattr(settings.paths, "pipeline_log_path", None) or getattr(
        settings, "pipeline_log_path", None
    )
    pipeline_log_path = None
    if raw_pipeline_log:
        from pathlib import Path

        raw_path = Path(raw_pipeline_log).expanduser()
        if raw_path.is_absolute():
            pipeline_log_path = str(raw_path)
        else:
            # Anchor relative paths to the repository root so logs stay in-tree.
            repo_root = Path(__file__).resolve().parents[1]
            pipeline_log_path = str((repo_root / raw_path).resolve())

    rg_settings = getattr(settings, "round_gate", None)
    round_gate_config = RoundGateConfig(
        black_luma_threshold=getattr(rg_settings, "luma_thr", 6.0),
        black_ratio_threshold=getattr(rg_settings, "ratio_thr", 0.90),
        black_min_frames=getattr(rg_settings, "min_frames", 30),
        warmup_frames=getattr(rg_settings, "warmup_frames", 10),
        first_round_hud_optional=getattr(rg_settings, "first_round_hud_optional", True),
    )

    loop_cfg = LoopConfig(
        base_w=384,
        base_h=224,
        window_substr=window_substr,
        portrait_p1=hud_config.get("portrait_p1", (5, 42, 34, 45)),
        portrait_p2=hud_config.get("portrait_p2", (348, 42, 377, 45)),
        roi_hp_p1=hud_config.get("roi_hp_p1", ROI_HP_P1),
        roi_hp_p2=hud_config.get("roi_hp_p2", ROI_HP_P2),
        roi_meter_p1=hud_config.get("roi_meter_p1", ROI_METER_P1),
        roi_meter_p2=hud_config.get("roi_meter_p2", ROI_METER_P2),
        roi_meter_digit_p1=hud_config.get("roi_meter_digit_p1", ROI_METER_DIGIT_P1),
        roi_meter_digit_p2=hud_config.get("roi_meter_digit_p2", ROI_METER_DIGIT_P2),
        hsv_meter_ranges=hud_config.get("hsv_meter_ranges", HSV_METER_RANGES),
        thresh_meter_fraction=hud_config.get(
            "thresh_meter_fraction", THRESH_METER_FRACTION
        ),
        hit_thresh=args.hit_thresh,
        hit_window=args.hit_window,
        debug=debug_flag,
        pipeline_log_path=pipeline_log_path,
        metrics_log_every=getattr(
            getattr(settings, "telemetry", None), "log_each_n_frames", 15
        ),
        identity_actions_gate=getattr(settings.identity, "actions_gate", "locked"),
        identity_confidence_gate_threshold=getattr(
            settings.identity, "min_confidence", None
        ),
        round_gate_config=round_gate_config,
    )

    capture = components.get("capture")
    if capture is None:
        from sf3_agent.runtime.vision_provider import WindowCapture

        capture = WindowCapture(loop_cfg.window_substr)

    detector_backend = components.get("detector")

    detector_backend_name = (args.det_backend or settings.detector.backend).lower()
    detector_model_path = (
        args.model if args.model is not None else settings.detector.model_path
    )
    detector_conf = args.conf if args.conf is not None else settings.detector.conf_thr
    detector_iou = args.iou if args.iou is not None else settings.detector.iou_thr
    detector_imgsz = (
        args.imgsz if args.imgsz is not None else settings.detector.img_size
    )
    detector_max_det = (
        args.max_det if args.max_det is not None else settings.detector.max_det
    )
    device_str = args.device or (
        "cuda:%d" % settings.device.cuda_device if settings.device.use_cuda else "cpu"
    )
    half_flag = bool(args.half and device_str.lower().startswith("cuda"))

    override_detector = any(
        [
            args.model is not None,
            args.det_backend is not None,
            args.imgsz is not None,
            args.conf is not None,
            args.iou is not None,
            args.max_det is not None,
            args.device is not None,
            args.half,
        ]
    )

    detector_backend = components.get("detector")
    if override_detector or detector_backend is None:
        if detector_backend_name == "yolov8" and not detector_model_path:
            raise ValueError(
                "Se requiere --model o detector.model_path para backend yolov8"
            )
        detector_backend = build_detector_backend(
            backend=detector_backend_name,
            model_path=detector_model_path,
            img_size=detector_imgsz,
            conf=detector_conf,
            iou=detector_iou,
            max_det=detector_max_det,
            device=device_str,
            cuda_device=settings.device.cuda_device,
            half=half_flag,
        )
        if not hasattr(detector_backend, "detect") or not hasattr(
            detector_backend, "detect_all"
        ):
            detector_backend = LegacyVisionProviderAdapter(detector_backend)

    detector = detector_backend
    try:
        dbg.info("model.names", names=detector.class_names)
    except Exception:
        dbg.warn("no se pudo imprimir model.names")

    tracker = components.get("tracker")
    tracker_shadow = components.get("tracker_shadow")
    proj_tracker = components.get("projectile_tracker")

    if args.play:
        input_component = components.get("input") or {}
        backend_kind = getattr(settings.input, "backend", "win32")
        rate_limit = getattr(settings.input, "rate_limit_cmds_per_sec", None)
        backend_instance = None
        rate_limiter_instance = None
        if isinstance(input_component, dict):
            backend_kind = input_component.get("backend", backend_kind)
            rate_limit = input_component.get("rate_limit", rate_limit)
            backend_instance = input_component.get("backend_instance")
            rate_limiter_instance = input_component.get("rate_limiter")
        io_backend = InputIO(
            default_inter_step_ms=args.interstep_ms,
            window_keywords=[loop_cfg.window_substr],
            backend=backend_instance,
            backend_kind=backend_kind,
            rate_limiter=rate_limiter_instance,
            rate_limit_cmds_per_sec=(
                None if rate_limiter_instance is not None else rate_limit
            ),
        )
        if not io_backend.focus_window():
            dbg.warn("window.focus_failed", substr=loop_cfg.window_substr)

        clock = components.get("clock")
        fps_target = getattr(clock, "target_fps", None)
        io_backend.enable_frame_clock(fps=fps_target or 59.94)

        io_backend.set_atomic_default(True, 1, 0)

    policy_backend = build_policy_backend(
        base_kind=base_kind,
        catalog_name=catalog_name,
        default_cooldown_ms=base_cooldown,
        default_i_am_p1=(catalog_name != "P2"),
        overrides=overrides,
        io_backend=io_backend,
        defense_cfg=getattr(settings, "defense", None),
    )
    controller_adapter = policy_backend.get_controller()
    dbg.info(
        "policy.selected",
        selected=overrides.kind or base_kind,
        cls=policy_backend.policy.__class__.__name__,
    )

    hud_bundle = components.get("hud") or {}
    hud_compute = hud_bundle.get("compute") or {
        "health": compute_health_from_roi,
        "meter": compute_meter_from_roi,
        "stock_ge1": meter_stock_ge1_from_digit_hybrid,
    }
    hud_stabilizers = hud_bundle.get("stabilizers") or {
        "p1": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
        "p2": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
    }

    renderer = components.get("renderer")

    try:
        run_loop(
            capture=capture,
            i_am_p1=(args.iam.upper() == "P1"),
            detector=detector,
            tracker=tracker,
            tracker_shadow=tracker_shadow,
            hud_compute=hud_compute,
            hud_stabilizers=hud_stabilizers,
            face_hist_from_roi_bgr=hs_hist_from_roi_bgr,
            policy_backend=policy_backend,
            io=controller_adapter,
            renderer=renderer,
            metrics=metrics,
            projectile_tracker=proj_tracker,
            cfg=loop_cfg,
        )
    finally:
        if metrics is not None:
            try:
                metrics.dump()
            except Exception:
                pass


if __name__ == "__main__":
    main()
