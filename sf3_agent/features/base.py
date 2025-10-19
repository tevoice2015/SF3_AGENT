from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from sf3_agent.policy.context import PolicyContext
    from sf3_agent.runtime.loop_pipeline import PipelineOutput


@dataclass(frozen=True)
class FeatureVector:
    data: Dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


class FeatureExtractor(Protocol):
    """Transforms pipeline or policy context into ML-ready feature payloads."""

    def from_pipeline(self, output: "PipelineOutput") -> FeatureVector: ...

    def from_policy_context(self, ctx: "PolicyContext") -> FeatureVector: ...
