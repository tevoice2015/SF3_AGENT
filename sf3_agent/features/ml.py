from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

from .base import FeatureExtractor, FeatureVector

FEATURE_SET = "ml_flat_v1"


@dataclass
class MLFlatFeatureExtractor(FeatureExtractor):
    @property
    def feature_set(self) -> str:
        return FEATURE_SET

    def from_pipeline(self, output):
        return FeatureVector(self._build(output.state_bundle.state))

    def from_policy_context(self, ctx):
        return FeatureVector(self._build(ctx.state))

    def _build(self, state) -> Dict[str, Any]:
        hud = state.hud
        tracking = state.tracking
        width, height = state.base_size

        features: Dict[str, Any] = {
            "hp_p1_norm": hud.hp_p1 / 100.0,
            "hp_p2_norm": hud.hp_p2 / 100.0,
            "meter_p1_norm": hud.meter_p1 / 100.0,
            "meter_p2_norm": hud.meter_p2 / 100.0,
            "recent_hit_on_p1": float(hud.recent_hit_on_p1),
            "recent_hit_on_p2": float(hud.recent_hit_on_p2),
        }

        def _normalize_bbox(cxcywh, prefix: str) -> None:
            if not cxcywh:
                return
            cx, cy, w, h = cxcywh
            features[f"{prefix}_cx_norm"] = cx / width
            features[f"{prefix}_cy_norm"] = cy / height
            features[f"{prefix}_w_norm"] = w / width
            features[f"{prefix}_h_norm"] = h / height

        _normalize_bbox(tracking.cxcywh_p1, "p1")
        _normalize_bbox(tracking.cxcywh_p2, "p2")

        features["id_confidence"] = tracking.identity_confidence or 0.0
        features["id_gap_h0"] = tracking.identity_gap or 0.0
        features["id_uncertain_streak"] = float(tracking.identity_uncertain_streak or 0)

        return features
