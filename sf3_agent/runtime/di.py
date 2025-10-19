from typing import Any, Dict
import time

from .settings.schema import AppSettings
from .clock import Clock
from .detector.registry import build_detector_backend
from .policy_factory import build_policy_backend as build_policy_backend_from_cfg
from .projectile_tracker import ProjectileTracker
from sf3_agent.ports.policy import PolicyBackend
from sf3_agent.runtime.tracking import IdentityTracker
from .input_backend import build_input_backend, MockInputBackend
from .rate_limiter import CommandRateLimiter
from sf3_agent.identity import (
    IdentityConfig,
    IdentityTrackerV2,
    DetectionDictFeatureProvider,
)
from sf3_agent.identity.resolver import IdentityResolver
from sf3_agent.runtime.vision_provider import WindowCapture
from sf3_agent.runtime.vision_provider_legacy_adapter import (
    LegacyVisionProviderAdapter,
)
from sf3_agent.common.metrics import MetricsManager
from sf3_agent.runtime.tracking.identity_v2_adapter import IdentityTrackerV2Adapter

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
    device = f"cuda:{cfg.device.cuda_device}" if cfg.device.use_cuda else "cpu"
    backend = build_detector_backend(
        backend=cfg.detector.backend,
        model_path=cfg.detector.model_path,
        img_size=cfg.detector.img_size,
        conf=cfg.detector.conf_thr,
        iou=cfg.detector.iou_thr,
        max_det=cfg.detector.max_det,
        device=device,
        cuda_device=cfg.device.cuda_device,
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
    )


def _build_identity_config(cfg: AppSettings) -> IdentityConfig:
    identity = cfg.identity
    return IdentityConfig(
        anchor_samples_min=identity.anchor_samples_min,
        anchor_max_samples=identity.anchor_samples_max,
        anchor_min_conf=identity.anchor_min_conf,
        anchor_max_iou=identity.anchor_max_iou,
        jump_thresh=identity.jump_thresh,
        u_delta=identity.u_delta,
        color_part_weights=identity.color_part_weights,
        id_w_color=identity.id_w_color,
        id_w_shape=identity.id_w_shape,
        id_cooldown_frames=identity.id_cooldown_frames,
        missing_part_penalty=identity.missing_part_penalty,
        strict_policy=identity.strict_policy,
        side_bias=identity.side_bias,
    )


def build_tracker(cfg: AppSettings) -> IdentityTracker:
    return IdentityTracker()


def build_tracker_shadow(cfg: AppSettings):
    if cfg.identity_backend != "v2_shadow":
        return None
    identity_cfg = _build_identity_config(cfg)
    provider = DetectionDictFeatureProvider()
    resolver = IdentityResolver(identity_cfg, provider)
    tracker = IdentityTrackerV2(identity_cfg, provider, resolver)
    return IdentityTrackerV2Adapter(
        config=identity_cfg,
        tracker=tracker,
        provider=provider,
        resolver=resolver,
    )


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
    "capture": build_capture,
    "clock": build_clock,
    "input": build_input,
    "detector": build_detector,
    "renderer": build_renderer,
    "policy_backend": build_policy_backend_component,
    "tracker": build_tracker,
    "tracker_shadow": build_tracker_shadow,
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
