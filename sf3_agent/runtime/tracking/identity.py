from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sf3_agent.domain import Det, Track as DTrack, TrackingSnapshot as DTracking
from sf3_agent.ports.identity import IdentityTrackerPort
from .legacy_identity import IdentityTrackerConfig, hs_hist_from_roi_bgr
from .legacy_identity_adapter import LegacyIdentityAdapter as LegacyIdentityTracker


def _xywh_to_xyxy(bb: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = bb
    x2 = x + w
    y2 = y + h
    return (x, y, x2, y2)


class IdentityTracker(IdentityTrackerPort):
    """Domain-facing adapter for the legacy identity tracker."""

    def __init__(self, config: Optional[IdentityTrackerConfig] = None) -> None:
        self._impl = LegacyIdentityTracker(config=config)
        self._frame: Optional[np.ndarray] = None
        self._face_p1_hist: Any = None
        self._face_p2_hist: Any = None

    # ------------------------------------------------------------------ Legacy passthroughs
    def reset(self) -> None:
        self._impl.reset()
        self._frame = None
        self._face_p1_hist = None
        self._face_p2_hist = None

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

    # ------------------------------------------------------------------ Frame handling
    def set_frame(self, frame_bgr: np.ndarray) -> None:
        """Store the current frame before invoking ``step``."""
        self._frame = frame_bgr

    def set_face_histograms(self, face_p1: Any, face_p2: Any) -> None:
        self._face_p1_hist = face_p1
        self._face_p2_hist = face_p2

    def step(self, frame_idx: int, dets: List[Det]) -> DTracking:
        if self._frame is None:
            raise RuntimeError(
                "IdentityTracker.step requires set_frame() to be called first."
            )

        legacy_dets: List[Dict[str, Any]] = []
        for det in dets or []:
            cls_name = det.cls
            if cls_name == "projectile":
                legacy_cls = "projectile"
            elif cls_name == "fighter":
                legacy_cls = "fighter"
            else:
                continue

            x1, y1, x2, y2 = det.xyxy
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            legacy_dets.append(
                {
                    "bb": (int(x1), int(y1), int(w), int(h)),
                    "conf": float(det.conf),
                    "cls": legacy_cls,
                }
            )

        bbox_p1, bbox_p2, _ = self._impl.update(
            self._frame, legacy_dets, self._face_p1_hist, self._face_p2_hist
        )
        self._frame = None
        self._face_p1_hist = None
        self._face_p2_hist = None

        tracks: List[DTrack] = []
        if bbox_p1 is not None:
            tracks.append(
                DTrack(
                    track_id=1,
                    cls="p1",
                    xyxy=_xywh_to_xyxy(bbox_p1),
                    age=0,
                    last_seen=frame_idx,
                )
            )
        if bbox_p2 is not None:
            tracks.append(
                DTrack(
                    track_id=2,
                    cls="p2",
                    xyxy=_xywh_to_xyxy(bbox_p2),
                    age=0,
                    last_seen=frame_idx,
                )
            )

        return DTracking(frame_idx=frame_idx, tracks=tracks)


__all__ = ["IdentityTracker", "IdentityTrackerConfig", "hs_hist_from_roi_bgr"]
