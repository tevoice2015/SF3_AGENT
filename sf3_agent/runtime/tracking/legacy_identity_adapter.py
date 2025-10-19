"""Compatibility adapter that proxies the legacy tracker API to IdentityService v2."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from sf3_agent.identity import IdentityConfig, IdentityService

from .legacy_identity import (
    IdentityTrackerConfig,
    LegacyIdentityTracker as _LegacyIdentityImpl,
    hs_hist_from_roi_bgr,
)


FighterDet = Dict[str, Any]


def _ensure_bbox(det: FighterDet) -> Optional[Tuple[float, float, float, float]]:
    bb = det.get("bb") or det.get("bbox")
    if not isinstance(bb, (tuple, list)) or len(bb) < 4:
        return None
    try:
        return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    except (TypeError, ValueError):
        return None


class LegacyIdentityAdapter:
    """Adapter that keeps the legacy tracker API while mirroring data into IdentityService."""

    def __init__(
        self,
        config: Optional[IdentityTrackerConfig] = None,
        *,
        identity_config: Optional[IdentityConfig] = None,
    ) -> None:
        self._impl = _LegacyIdentityImpl(config=config)
        self._identity = IdentityService(
            config=identity_config or IdentityConfig.from_env()
        )

    # ------------------------------------------------------------------ Legacy passthroughs
    def reset(self) -> None:
        self._impl.reset()

    def set_perspective(self, i_am_p1: bool) -> None:
        self._impl.set_perspective(i_am_p1)

    def ready_for_policy(self) -> bool:
        return self._impl.ready_for_policy()

    @property
    def last_trace(self) -> Dict[str, Any]:
        return self._impl.last_trace

    @property
    def cfg(self) -> IdentityTrackerConfig:
        return self._impl.cfg

    @property
    def bb_p1(self) -> Optional[Tuple[int, int, int, int]]:
        return getattr(self._impl, "bb_p1", None)

    @property
    def bb_p2(self) -> Optional[Tuple[int, int, int, int]]:
        return getattr(self._impl, "bb_p2", None)

    @property
    def inited(self) -> bool:
        return bool(getattr(self._impl, "inited", False))

    @property
    def palette_locked(self) -> bool:
        return bool(getattr(self._impl, "palette_locked", False))

    def update(self, frame_bgr, dets, face_p1_hist, face_p2_hist):
        return self._impl.update(frame_bgr, dets, face_p1_hist, face_p2_hist)

    # ------------------------------------------------------------------ IdentityService v2 facade
    def reset_round(self) -> None:
        """Reset IdentityService sampling state without touching legacy anchors."""
        self._identity.reset_round()

    def feed(
        self,
        det_p1: FighterDet,
        det_p2: FighterDet,
        frame_w: float,
        frame_h: float,
        *,
        frame_idx: Optional[int] = None,
        sampling_enabled: bool = True,
    ) -> None:
        """Forward fighter detections into the IdentityService sampler."""
        bbox_p1 = _ensure_bbox(det_p1)
        bbox_p2 = _ensure_bbox(det_p2)
        if bbox_p1 is None or bbox_p2 is None:
            return
        # Build lightweight dicts with the keys expected by IdentityService.
        norm_det_p1: Dict[str, Any] = {
            "conf": float(det_p1.get("conf", 0.0)),
            "bbox": bbox_p1,
            "signature_parts": det_p1.get("signature_parts") or det_p1.get("parts"),
        }
        norm_det_p2: Dict[str, Any] = {
            "conf": float(det_p2.get("conf", 0.0)),
            "bbox": bbox_p2,
            "signature_parts": det_p2.get("signature_parts") or det_p2.get("parts"),
        }
        try:
            self._identity.feed(norm_det_p1, norm_det_p2, frame_w, frame_h)
        except Exception:
            # IdentityService is still experimental; ensure legacy flow is never interrupted.
            return


__all__ = ["LegacyIdentityAdapter", "IdentityTrackerConfig", "hs_hist_from_roi_bgr"]
