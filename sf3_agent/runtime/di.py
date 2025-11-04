from typing import Any, Dict
import time

from .settings.schema import AppSettings
from .clock import Clock
from .detector.registry import build_detector_backend
from .policy_factory import build_policy_backend as build_policy_backend_from_cfg
from .projectile_tracker import ProjectileTracker
from sf3_agent.ports.policy import PolicyBackend
from sf3_agent.runtime.tracking import IdentityTracker, IdentityTrackerConfig
from .input_backend import build_input_backend, MockInputBackend
from .rate_limiter import CommandRateLimiter
from sf3_agent.runtime.vision_provider import WindowCapture
from sf3_agent.runtime.vision_provider_legacy_adapter import (
    LegacyVisionProviderAdapter,
)
from sf3_agent.common.metrics import MetricsManager

from sf3_agent.runtime.tracking.v3_adapter import IdentityTrackerV3Adapter

try:
    from .renderer_debug import DebugRenderer
except Exception:  # pragma: no cover
    DebugRenderer = None  # type: ignore

from sf3_agent.runtime.hud_utils import LocalMeterStabilizer
from sf3_agent.runtime.hud_parser import (
    compute_health_from_roi,
    compute_meter_from_roi,
    meter_stock_ge1_from_digit_hybrid,
    HSV_METER_RANGES,
    THRESH_METER_FRACTION,
)


def build_identity(cfg: AppSettings):
    backend = getattr(cfg, "identity_backend", "legacy") or "legacy"
    if backend == "v3":
        # Si quieres leer params del YAML y pasarlos al V3, hazlo aquí:
        # v3cfg = IdentityV3Config( ... )
        return IdentityTrackerV3Adapter()
    # default: legacy como hoy
    return IdentityTracker(IdentityTrackerConfig.from_settings(cfg))


def build_capture(cfg: AppSettings):
    try:
        target = getattr(cfg.video, "target_window_title", None)
        return WindowCapture(target or "Street Fighter III 3rd Strike")
    except Exception:
        return None


def build_clock(cfg: AppSettings) -> Clock:
    return Clock(target_fps=cfg.video.fps_target)


def build_input(cfg: AppSettings) -> Dict[str, Any]:
    backend_kind = getattr(cfg.input, "backend", "win32") or "win32"
    rate_limit = getattr(cfg.input, "rate_limit_cmds_per_sec", 0) or 0
    keywords = []
    target_window = getattr(cfg.video, "target_window_title", None)
    if isinstance(target_window, str) and target_window.strip():
        keywords.append(target_window)

    backend_instance = None
    try:
        backend_instance = build_input_backend(
            kind=backend_kind,
            window_keywords=keywords or None,
        )
    except ImportError:
        if backend_kind.lower() != "mock":
            backend_instance = MockInputBackend()
    except Exception:
        backend_instance = None

    rate_limiter = CommandRateLimiter(rate_limit) if int(rate_limit) > 0 else None

    return {
        "backend": backend_kind,
        "backend_instance": backend_instance,
        "rate_limit": rate_limit,
        "rate_limiter": rate_limiter,
        "window_keywords": keywords or None,
    }


def build_detector(cfg: AppSettings):
    det_cfg = cfg.detector
    weights = det_cfg.weights or det_cfg.model_path
    imgsz = det_cfg.imgsz or det_cfg.img_size or 384
    conf = det_cfg.conf if det_cfg.conf is not None else det_cfg.conf_thr or 0.35
    iou = det_cfg.iou if det_cfg.iou is not None else det_cfg.iou_thr or 0.45

    device_hint = det_cfg.device
    if device_hint is None:
        device_hint = f"cuda:{cfg.device.cuda_device}" if cfg.device.use_cuda else "cpu"
    elif isinstance(device_hint, int):
        device_hint = f"cuda:{device_hint}"

    backend = build_detector_backend(
        backend=det_cfg.backend,
        model_path=det_cfg.model_path,
        weights=weights,
        img_size=imgsz,
        imgsz=imgsz,
        conf=conf,
        conf_thr=det_cfg.conf_thr,
        iou=iou,
        iou_thr=det_cfg.iou_thr,
        max_det=det_cfg.max_det,
        classes=det_cfg.classes,
        device=device_hint,
        cuda_device=cfg.device.cuda_device,
        trt_workspace_gb=det_cfg.trt_workspace_gb,
        half=False,
    )
    if hasattr(backend, "detect") and hasattr(backend, "detect_all"):
        return backend
    try:
        return LegacyVisionProviderAdapter(backend)
    except Exception:
        return backend


def build_renderer(cfg: AppSettings):
    if DebugRenderer is None:
        return None
    if not cfg.renderer.enabled:
        return None
    renderer = DebugRenderer(HSV_METER_RANGES, THRESH_METER_FRACTION)
    config = cfg.renderer
    try:
        renderer.set_mode(config.mode)
    except Exception:
        pass
    try:
        renderer.set_window_title(config.window_title)
    except Exception:
        pass
    overlay_cfg = getattr(config, "overlay", None)
    if overlay_cfg is not None:
        try:
            renderer.configure_overlay(
                show_bboxes=overlay_cfg.show_bboxes,
                show_tracks=overlay_cfg.show_tracks,
                show_hud=overlay_cfg.show_hud,
                show_fps=overlay_cfg.show_fps,
                show_latency=overlay_cfg.show_latency,
                show_inputs=overlay_cfg.show_inputs,
            )
        except Exception:
            pass
    return renderer


def build_policy_backend_component(cfg: AppSettings) -> PolicyBackend:
    catalog_name = (cfg.policy.catalog_name or "").strip().upper()
    base_kind = getattr(cfg.policy, "kind", "scripted") or "scripted"
    cooldown_ms = getattr(cfg.policy, "cooldown_ms", 90)
    i_am_p1 = catalog_name != "P2"

    return build_policy_backend_from_cfg(
        base_kind=base_kind,
        catalog_name=catalog_name,
        default_cooldown_ms=cooldown_ms,
        default_i_am_p1=i_am_p1,
        overrides=None,
        io_backend=None,
        defense_cfg=getattr(cfg, "defense", None),
    )


def build_tracker(cfg: AppSettings) -> IdentityTracker:
    identity_cfg = IdentityTrackerConfig(
        assoc_alpha=cfg.identity.assoc_alpha,
        assoc_beta=cfg.identity.assoc_beta,
        assoc_gamma=cfg.identity.assoc_gamma,
        freeze_iou=cfg.identity.freeze_iou,
        freeze_frames=cfg.identity.freeze_frames,
        cooldown_frames=cfg.identity.cooldown_frames,
        flip_guard_frames=cfg.identity.flip_guard_frames,
        hist_bins=cfg.identity.hist_bins,
        ema_tau=cfg.identity.ema_tau,
        ttl_frames=cfg.identity.ttl_frames,
        round_start_grace=cfg.identity.round_start_grace,
        seed_check_interval_frames=cfg.identity.seed_check_interval_frames,
        seed_margin=cfg.identity.seed_margin,
        min_confidence=cfg.identity.min_confidence,
    )
    return IdentityTracker(config=identity_cfg)


def build_projectile_tracker(cfg: AppSettings):
    return ProjectileTracker()


def build_hud(cfg: AppSettings) -> Dict[str, Any]:
    compute = {
        "health": compute_health_from_roi,
        "meter": compute_meter_from_roi,
        "stock_ge1": meter_stock_ge1_from_digit_hybrid,
    }
    stabilizers = {
        "p1": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
        "p2": LocalMeterStabilizer(window=7, blank_grace=6, min_cols_frac=0.06),
    }
    config = {
        "portrait_p1": tuple(cfg.hud.portrait_p1),
        "portrait_p2": tuple(cfg.hud.portrait_p2),
        "roi_hp_p1": tuple(cfg.hud.roi_hp_p1),
        "roi_hp_p2": tuple(cfg.hud.roi_hp_p2),
        "roi_meter_p1": tuple(cfg.hud.roi_meter_p1),
        "roi_meter_p2": tuple(cfg.hud.roi_meter_p2),
        "roi_meter_digit_p1": tuple(cfg.hud.roi_meter_digit_p1),
        "roi_meter_digit_p2": tuple(cfg.hud.roi_meter_digit_p2),
        "hsv_meter_ranges": tuple(
            (
                tuple(int(x) for x in lo),
                tuple(int(x) for x in hi),
            )
            for lo, hi in cfg.hud.hsv_meter_ranges
        ),
        "thresh_meter_fraction": float(cfg.hud.thresh_meter_fraction),
        "mode": cfg.hud.mode,
    }
    return {
        "compute": compute,
        "stabilizers": stabilizers,
        "config": config,
    }


def build_telemetry(cfg: AppSettings):
    telemetry_cfg = getattr(cfg, "telemetry", None)
    enabled = True
    log_each = None
    if telemetry_cfg is not None:
        enabled = getattr(telemetry_cfg, "enabled", True)
        log_each = getattr(telemetry_cfg, "log_each_n_frames", None)
    if not enabled:
        return None
    run_id = time.strftime("%Y%m%d-%H%M%S")
    app_name = f"sf3-{getattr(cfg, 'profile', 'agent')}"
    metrics = MetricsManager(app=app_name, run_id=run_id)
    if log_each is not None and int(log_each) > 0:
        metrics.log_every_n = max(1, int(log_each))
    return metrics


REGISTRY_BUILDERS = {
    "identity": build_identity,
    "capture": build_capture,
    "clock": build_clock,
    "input": build_input,
    "detector": build_detector,
    "renderer": build_renderer,
    "policy_backend": build_policy_backend_component,
    "tracker": build_tracker,
    "projectile_tracker": build_projectile_tracker,
    "hud": build_hud,
    "telemetry": build_telemetry,
}


def build_all(cfg: AppSettings) -> Dict[str, Any]:
    components: Dict[str, Any] = {}
    for name, factory in REGISTRY_BUILDERS.items():
        try:
            components[name] = factory(cfg)
        except Exception:
            components[name] = None
    return components
