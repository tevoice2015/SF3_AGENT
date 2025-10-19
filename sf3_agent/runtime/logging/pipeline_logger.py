from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TextIO
import json

from sf3_agent.runtime.loop_pipeline import PipelineOutput
from sf3_agent.features import FeatureExtractor, LegacyFeatureExtractor


@dataclass
class PipelineLogger:
    """Hookable logger that captures each pipeline output and derived features."""

    path: Path
    feature_extractor: FeatureExtractor = field(default_factory=LegacyFeatureExtractor)
    append: bool = True
    _fh: Optional[TextIO] = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        mode = "a" if self.append else "w"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open(mode, encoding="utf-8")

    def __call__(self, output: PipelineOutput) -> None:
        if self._fh is None:
            return
        features = self.feature_extractor.from_pipeline(output)
        record = {
            "frame_index": output.frame_index,
            "timestamp": output.timestamp,
            "features": features.data,
        }
        json.dump(record, self._fh)
        self._fh.write("\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
            finally:
                self._fh.close()
            self._fh = None

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        self.close()
