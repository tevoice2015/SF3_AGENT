from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from typing import TYPE_CHECKING

from sf3_agent.state import build_telemetry

from .base import FeatureExtractor, FeatureVector

if TYPE_CHECKING:
    from sf3_agent.policy.context import PolicyContext
    from sf3_agent.runtime.loop_pipeline import PipelineOutput


@dataclass
class LegacyFeatureExtractor(FeatureExtractor):
    """Reuses existing GameState.telemetry view while supporting PipelineOutput."""

    include_extras: bool = True

    def _build_map(self, state) -> Dict[str, Any]:
        return dict(build_telemetry(state, include_extras=self.include_extras))

    def from_pipeline(self, output: "PipelineOutput") -> FeatureVector:
        return FeatureVector(self._build_map(output.state_bundle.state))

    def from_policy_context(self, ctx: "PolicyContext") -> FeatureVector:
        return FeatureVector(self._build_map(ctx.state))
