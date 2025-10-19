from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

BBox = tuple[int, int, int, int]
DetectionTuple = tuple[BBox, float]
DetectionDict = Mapping[str, Any]


@runtime_checkable
class FrameCapture(Protocol):
    """Minimal interface expected for video capture backends."""

    def grab_client(self) -> tuple[np.ndarray, int, int]:
        """Return an RGB/BGR frame plus its native width/height."""
        ...


@runtime_checkable
class Detector(Protocol):
    """Detector backend used by the vision pipeline."""

    @property
    def class_names(self) -> Mapping[int, str]: ...

    def detect(self, frame_bgr: np.ndarray) -> Sequence[DetectionTuple]: ...

    def detect_all(self, frame_bgr: np.ndarray) -> Sequence[DetectionDict]: ...
