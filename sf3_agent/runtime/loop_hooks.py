"""Helper utilities for runtime main loop orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2


class EscapeWatcher:
    """Handles ESC key detection so the main loop can stay tidy."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = False
        self._user32 = None
        self._esc_was_down = False
        if not enabled:
            return
        try:
            import ctypes

            self._user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            self.enabled = True
        except Exception:
            self.enabled = False

    def should_stop(self) -> bool:
        if not self.enabled or self._user32 is None:
            return False
        esc_is_down = bool(self._user32.GetAsyncKeyState(0x1B) & 0x8000)
        should_stop = esc_is_down and not self._esc_was_down
        self._esc_was_down = esc_is_down
        return should_stop


@dataclass
class RenderInputs:
    hp_p1: float
    hp_p2: float
    hp_drop_p1: float
    hp_drop_p2: float
    meter_p1: float
    meter_p2: float
    mtr_gain_p1: float
    mtr_gain_p2: float
    stock_ge1_p1: bool
    stock_ge1_p2: bool
    roi_m1: Any
    roi_m2: Any
    dets: Sequence[Any]
    projectiles: Sequence[Any]
    detect_time_ms: float
    hud_time_ms: float
    observation_time_ms: float
    policy_time_ms: float
    input_time_ms: float
    telemetry_debug_time_ms: float


def render_debug_frame(
    renderer,
    cfg,
    vis,
    tracking_artifacts,
    render_inputs: RenderInputs,
) -> bool:
    """Draw debug overlays and returns True if the loop should stop."""

    tracker_ready = bool(getattr(tracking_artifacts, "tracker_ready", False))
    bbox_p1 = getattr(tracking_artifacts, "bbox_p1", None)
    bbox_p2 = getattr(tracking_artifacts, "bbox_p2", None)
    lock = 1.0 if (tracker_ready or (bbox_p1 and bbox_p2)) else 0.0

    try:
        renderer.draw(
            vis=vis,
            cfg=cfg,
            hp_p1=render_inputs.hp_p1,
            hp_p2=render_inputs.hp_p2,
            hp_drop_p1=render_inputs.hp_drop_p1,
            hp_drop_p2=render_inputs.hp_drop_p2,
            meter_p1=render_inputs.meter_p1,
            meter_p2=render_inputs.meter_p2,
            mtr_gain_p1=render_inputs.mtr_gain_p1,
            mtr_gain_p2=render_inputs.mtr_gain_p2,
            stock_ge1_p1=render_inputs.stock_ge1_p1,
            stock_ge1_p2=render_inputs.stock_ge1_p2,
            roi_m1=render_inputs.roi_m1,
            roi_m2=render_inputs.roi_m2,
            dets=render_inputs.dets,
            p1bb=bbox_p1,
            p2bb=bbox_p2,
            projectiles=list(render_inputs.projectiles),
            t_hud_ms=float(render_inputs.hud_time_ms),
            t_obs_ms=float(render_inputs.observation_time_ms),
            t_policy_ms=float(render_inputs.policy_time_ms),
            t_input_ms=float(render_inputs.input_time_ms),
            t_telemetry_ms=float(render_inputs.telemetry_debug_time_ms),
            t_detect_ms=float(render_inputs.detect_time_ms),
            t_track_ms=float(getattr(tracking_artifacts, "tracking_time_ms", 0.0)),
            lock=lock,
        )
    except Exception:
        pass

    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
        cv2.destroyAllWindows()
        return True
    return False
