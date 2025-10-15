"""Detector interfaces for pluggable backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np

from sf3_agent.domain.contracts import DetectionSnapshot


class Detector(ABC):
    """High-level detector interface producing det.v1 snapshots."""

    @abstractmethod
    def infer(
        self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float
    ) -> DetectionSnapshot: ...


class Preprocessor(ABC):
    """Transforms an input frame into model-ready tensor plus metadata."""

    @abstractmethod
    def __call__(self, frame_bgr: np.ndarray) -> Dict[str, Any]: ...


class Postprocessor(ABC):
    """Transforms raw model output back into a DetectionSnapshot."""

    @abstractmethod
    def __call__(self, raw: Any, meta: Dict[str, Any]) -> DetectionSnapshot: ...
