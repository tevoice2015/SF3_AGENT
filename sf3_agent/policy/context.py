from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from sf3_agent.state import GameState
from sf3_agent.features import FeatureExtractor, LegacyFeatureExtractor, FeatureVector

try:
    from sf3_agent.domain import Observation
except Exception:  # pragma: no cover
    Observation = None  # type: ignore


@dataclass(frozen=True)
class PolicyContext:
    """Immutable bundle exposed to policies for decision making."""

    state: GameState
    observation: Optional["Observation"] = None
    extras: Optional[Mapping[str, Any]] = None
    feature_extractor: FeatureExtractor = field(
        default_factory=LegacyFeatureExtractor, repr=False
    )
    feature_set: Optional[str] = None
    _features: FeatureVector | None = field(init=False, default=None, repr=False)

    @property
    def hud(self):
        return self.state.hud

    @property
    def telemetry(self) -> Mapping[str, Any]:
        return self.state.telemetry

    @property
    def features(self) -> FeatureVector:
        cached = object.__getattribute__(self, "_features")
        if cached is None:
            extractor = object.__getattribute__(self, "feature_extractor")
            cached = extractor.from_policy_context(self)
            object.__setattr__(self, "_features", cached)
        return cached
