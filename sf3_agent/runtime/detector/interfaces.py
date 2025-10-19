"""Detector interfaces for pluggable backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

import numpy as np

from sf3_agent.domain import Det


class Detector(ABC):
    """High-level detector interface producing detection lists.
    Implementations must not assign player roles (p1/p2) or
    synthesize HUD-specific classes;detectors return only the
    model labels (e.g. \"fighter\", \"projectile\")."""

    @abstractmethod
    def infer(
        self, frame_bgr: np.ndarray, frame_idx: int, time_ms: float
    ) -> List[Det]: ...


class Preprocessor(ABC):
    """Transforms an input frame into model-ready tensor plus metadata."""

    @abstractmethod
    def __call__(self, frame_bgr: np.ndarray) -> Dict[str, Any]: ...


class Postprocessor(ABC):
    """Transforms raw model output back into a list of detections."""

    @abstractmethod
    def __call__(self, raw: Any, meta: Dict[str, Any]) -> List[Det]: ...
