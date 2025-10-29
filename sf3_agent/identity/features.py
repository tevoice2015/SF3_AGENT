"""Feature providers for per-detection signatures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, runtime_checkable

import numpy as np

from .signature import PlayerSignature, SignaturePart


@runtime_checkable
class FeatureProvider(Protocol):
    """Protocol for building per-detection signatures."""

    def parts_signature_for(self, det: Any) -> Optional[PlayerSignature]:
        """Return a PlayerSignature for the given detection, or None if unavailable."""
        ...


@dataclass(slots=True)
class LegacyFeatureProvider:
    """Adapter around existing crop/color helpers to build PlayerSignature objects."""

    cropper: Any
    color: Any

    _PARTS = ("torso", "pants", "fine")

    def parts_signature_for(self, det: Any) -> Optional[PlayerSignature]:
        try:
            parts: dict[str, Optional[SignaturePart]] = {}
            for part in self._PARTS:
                roi = self.cropper.crop(det, part)
                if roi is None:
                    parts[part] = None
                    continue

                hist = np.asarray(self.color.h_hist(roi), dtype=np.float32).reshape(-1)
                if hist.size == 0:
                    parts[part] = None
                    continue

                total = float(hist.sum())
                if total > 0.0:
                    hist = hist / total
                else:
                    hist = np.zeros_like(hist, dtype=np.float32)

                sv = tuple(float(v) for v in self.color.sv_mean(roi))  # type: ignore[arg-type]
                bgr = tuple(float(v) for v in self.color.bgr_mean(roi))  # type: ignore[arg-type]
                mode_bin = int(np.argmax(hist)) if hist.size else -1

                parts[part] = SignaturePart(
                    sv_median=(sv[0], sv[1]),
                    bgr_median=(bgr[0], bgr[1], bgr[2]),
                    hist_h=tuple(float(v) for v in hist),
                    dominant_h_bin=mode_bin,
                )

            return PlayerSignature(
                torso=parts.get("torso"),
                pants=parts.get("pants"),
                fine=parts.get("fine"),
            )
        except Exception:
            return None


@dataclass
class CachingFeatureProvider:
    """Wrap a FeatureProvider and cache results per frame."""

    base: FeatureProvider
    max_items: int = 64

    def __post_init__(self) -> None:
        self._frame_id: Optional[int] = None
        self._cache: Dict[int, PlayerSignature] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def set_frame_id(self, frame_id: int) -> None:
        if self._frame_id != frame_id:
            self._frame_id = frame_id
            self._cache.clear()

        if hasattr(self.base, "set_frame_id"):
            try:
                self.base.set_frame_id(frame_id)  # type: ignore[attr-defined]
            except Exception:
                pass

    def parts_signature_for(self, det: Any) -> Optional[PlayerSignature]:
        key = getattr(det, "det_id", id(det))
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        result = self.base.parts_signature_for(det)
        if result is None:
            return None

        self.cache_misses += 1
        if len(self._cache) >= max(1, self.max_items):
            # simple FIFO eviction: pop oldest inserted key
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
        self._cache[key] = result
        return result
