"""Identity orchestration service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .config import IdentityConfig
from .sampler import GoodFrameSampler
from .signature import ColorSignature, build_signature
from .uniqueness import ColorDeltaWeights, StrictBandsController, color_delta


@dataclass(slots=True)
class IdentityState:
    """Internal snapshot of identity evaluation."""

    signatures: Dict[str, ColorSignature] = field(default_factory=dict)
    delta: Optional[float] = None
    strict_mode: bool = False
    locked: bool = False


class IdentityService:
    """High-level identity sampler and evaluator."""

    def __init__(
        self,
        config: IdentityConfig | None = None,
        *,
        delta_weights: ColorDeltaWeights | None = None,
    ) -> None:
        self.config = config or IdentityConfig.from_env()
        self.sampler = GoodFrameSampler(self.config)
        self._controller = StrictBandsController(self.config.u_delta)
        self._delta_weights = delta_weights or ColorDeltaWeights()
        self._state = IdentityState()

    @property
    def strict_mode(self) -> bool:
        return self._state.strict_mode

    @property
    def locked(self) -> bool:
        return self._state.locked

    @property
    def color_gap(self) -> Optional[float]:
        return self._state.delta

    @property
    def signatures(self) -> Dict[str, ColorSignature]:
        return self._state.signatures

    def reset_round(self) -> None:
        """Reset sampler and evaluation state for a new round."""
        self.sampler.reset()
        self._controller.reset()
        self._state = IdentityState()

    def feed(
        self, det_p1: Any, det_p2: Any, frame_width: float, frame_height: float
    ) -> None:
        """Provide detections for the current frame."""
        if self._state.locked:
            return
        accepted = self.sampler.consider(det_p1, det_p2, frame_width, frame_height)
        if not accepted:
            return
        if not self.sampler.enough():
            return

        signatures = self._build_signatures()
        if len(signatures) < 2:
            return

        delta = color_delta(
            signatures["p1"],
            signatures["p2"],
            self._delta_weights,
        )
        self._controller.update(delta)
        locked = (not self._controller.strict_mode) or self.sampler.full()
        self._state = IdentityState(
            signatures=signatures,
            delta=delta,
            strict_mode=self._controller.strict_mode,
            locked=locked,
        )

    def resolve_identity(self, *args: Any, **kwargs: Any) -> Optional[str]:
        """Placeholder resolver to be expanded in future commits."""
        return None

    def _build_signatures(self) -> Dict[str, ColorSignature]:
        per_player: Dict[str, List[Mapping[str, Any]]] = {"p1": [], "p2": []}
        for sample in self.sampler.samples:
            for key in ("p1", "p2"):
                payload = sample.get(key)
                if not payload:
                    continue
                parts = payload.get("parts")
                if isinstance(parts, Mapping) and parts:
                    per_player[key].append(parts)
        signatures: Dict[str, ColorSignature] = {}
        for key, part_samples in per_player.items():
            if part_samples:
                signatures[key] = build_signature(part_samples)
        return signatures
