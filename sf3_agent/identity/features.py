"""Feature providers for per-detection signatures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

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
