from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from sf3_agent.domain import Det, Track as DTrack, TrackingSnapshot as DTracking
from sf3_agent.identity import (
    IdentityConfig,
    IdentityTrackerV2,
    DetectionDictFeatureProvider,
)
from sf3_agent.identity.resolver import IdentityResolver
from sf3_agent.ports.identity import IdentityTrackerPort


BBox = Tuple[float, float, float, float]


def _to_xyxy(bb: Optional[BBox]) -> Optional[Tuple[int, int, int, int]]:
    if not bb:
        return None
    x, y, w, h = bb
    x2 = x + w
    y2 = y + h
    return (
        int(round(x)),
        int(round(y)),
        int(round(x2)),
        int(round(y2)),
    )


class IdentityTrackerV2Adapter(IdentityTrackerPort):
    """Adapter exposing IdentityTrackerV2 through the runtime identity port."""

    def __init__(
        self,
        *,
        config: Optional[IdentityConfig] = None,
        tracker: Optional[IdentityTrackerV2] = None,
        provider: Optional[DetectionDictFeatureProvider] = None,
        resolver: Optional[IdentityResolver] = None,
    ) -> None:
        if tracker is None:
            config = config or IdentityConfig.from_env()
            provider = provider or DetectionDictFeatureProvider()
            resolver = resolver or IdentityResolver(config, provider)
            tracker = IdentityTrackerV2(
                cfg=config,
                provider=provider,
                resolver=resolver,
            )
        self._impl = tracker
        self._frame: Optional[np.ndarray] = None
        self._face_p1: Any = None
        self._face_p2: Any = None

    # ------------------------------------------------------------------ Compatibility helpers
    def reset_round(self) -> None:
        self._impl.reset_round()

    def feed(
        self,
        det_p1: Dict[str, Any],
        det_p2: Dict[str, Any],
        frame_w: float,
        frame_h: float,
        *,
        sampling_enabled: bool = True,
        frame_idx: Optional[int] = None,  # compatibility with legacy signature
    ) -> None:
        try:
            self._impl.process_frame(
                det_p1,
                det_p2,
                float(frame_w),
                float(frame_h),
                sampling_enabled,
            )
        except Exception:
            pass

    def process_frame(
        self,
        det_left: Dict[str, Any] | None,
        det_right: Dict[str, Any] | None,
        frame_width: float,
        frame_height: float,
        sampling_enabled: bool,
    ) -> None:
        self._impl.process_frame(
            det_left,
            det_right,
            frame_width,
            frame_height,
            sampling_enabled,
        )

    # ------------------------------------------------------------------ IdentityTrackerPort
    def set_frame(self, frame_bgr: np.ndarray) -> None:
        self._frame = frame_bgr

    def set_face_histograms(self, face_p1: Any, face_p2: Any) -> None:
        self._face_p1 = face_p1
        self._face_p2 = face_p2

    def step(self, frame_idx: int, dets: Sequence[Det]) -> DTracking:
        runtime = getattr(self._impl, "runtime", None)
        tracks: list[DTrack] = []
        if runtime is not None:
            p1_xyxy = _to_xyxy(getattr(runtime, "p1_bbox", None))
            p2_xyxy = _to_xyxy(getattr(runtime, "p2_bbox", None))
            if p1_xyxy is not None:
                tracks.append(
                    DTrack(
                        track_id=1, cls="p1", xyxy=p1_xyxy, age=0, last_seen=frame_idx
                    )
                )
            if p2_xyxy is not None:
                tracks.append(
                    DTrack(
                        track_id=2, cls="p2", xyxy=p2_xyxy, age=0, last_seen=frame_idx
                    )
                )
        self._frame = None
        self._face_p1 = None
        self._face_p2 = None
        return DTracking(frame_idx=frame_idx, tracks=tracks)

    def ready_for_policy(self) -> bool:
        runtime = getattr(self._impl, "runtime", None)
        if runtime is None:
            return False
        return bool(getattr(runtime, "locked", False))

    @property
    def last_trace(self) -> Dict[str, Any]:
        runtime = getattr(self._impl, "runtime", None)
        trace = getattr(runtime, "last_trace", None) if runtime else None
        return dict(trace) if isinstance(trace, dict) else {}

    @property
    def bb_p1(self) -> Optional[Tuple[int, int, int, int]]:
        runtime = getattr(self._impl, "runtime", None)
        return _to_xyxy(getattr(runtime, "p1_bbox", None)) if runtime else None

    @property
    def bb_p2(self) -> Optional[Tuple[int, int, int, int]]:
        runtime = getattr(self._impl, "runtime", None)
        return _to_xyxy(getattr(runtime, "p2_bbox", None)) if runtime else None

    @property
    def inited(self) -> bool:
        runtime = getattr(self._impl, "runtime", None)
        if runtime is None:
            return False
        return bool(
            getattr(runtime, "p1_bbox", None) or getattr(runtime, "p2_bbox", None)
        )

    @property
    def palette_locked(self) -> bool:
        runtime = getattr(self._impl, "runtime", None)
        if runtime is None:
            return False
        return bool(getattr(runtime, "locked", False))

    @property
    def runtime(self):
        return getattr(self._impl, "runtime", None)


__all__ = ["IdentityTrackerV2Adapter"]
