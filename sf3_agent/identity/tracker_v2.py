"""Shadow identity tracker that evaluates assignments without controlling gameplay."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from .config import IdentityConfig
from .features import FeatureProvider
from .resolver import IdentityResolver
from .sampler import GoodFrameSampler
from .signature import ColorSignature, PlayerSignature, SignaturePart, build_signature
from .state import IdentityRuntimeState, BBox
from .uniqueness import ColorDeltaWeights, StrictBandsController, color_delta


def _extract_bbox(det: Any) -> Optional[BBox]:
    if det is None:
        return None
    candidate = None
    if isinstance(det, Mapping):
        candidate = det.get("bbox") or det.get("bb")
    elif hasattr(det, "bbox"):
        candidate = getattr(det, "bbox")
    elif hasattr(det, "bb"):
        candidate = getattr(det, "bb")
    if isinstance(candidate, (list, tuple)) and len(candidate) == 4:
        try:
            return tuple(float(v) for v in candidate)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    return None


def _make_part(data: Mapping[str, Any]) -> Optional[SignaturePart]:
    hist = data.get("hist_h")
    sv = data.get("sv_mean")
    bgr = data.get("bgr_mean")
    if not (
        isinstance(hist, (list, tuple))
        and isinstance(sv, (list, tuple))
        and isinstance(bgr, (list, tuple))
    ):
        return None
    if len(hist) == 0:
        return None
    hist_tuple = tuple(float(v) for v in hist)
    total = sum(hist_tuple)
    if total > 0.0:
        hist_tuple = tuple(v / total for v in hist_tuple)
    mode_bin = int(max(range(len(hist_tuple)), key=lambda i: hist_tuple[i], default=0))
    return SignaturePart(
        sv_median=(float(sv[0]), float(sv[1] if len(sv) > 1 else sv[0])),
        bgr_median=(
            float(bgr[0]),
            float(bgr[1] if len(bgr) > 1 else bgr[0]),
            float(bgr[2] if len(bgr) > 2 else bgr[0]),
        ),
        hist_h=hist_tuple,
        dominant_h_bin=mode_bin,
    )


class DetectionDictFeatureProvider(FeatureProvider):
    """Feature provider that reads signature_parts from detection dictionaries."""

    _PARTS = ("torso", "pants", "fine")

    def parts_signature_for(self, det: Any) -> Optional[PlayerSignature]:
        parts = self._parts_map(det)
        if parts is None:
            return None
        part_objs: Dict[str, Optional[SignaturePart]] = {}
        for name in self._PARTS:
            data = parts.get(name)
            if isinstance(data, Mapping):
                part = _make_part(data)
                part_objs[name] = part
            else:
                part_objs[name] = None
        if all(part_obj is None for part_obj in part_objs.values()):
            return None
        return PlayerSignature(
            torso=part_objs.get("torso"),
            pants=part_objs.get("pants"),
            fine=part_objs.get("fine"),
        )

    def _parts_map(self, det: Any) -> Optional[Mapping[str, Any]]:
        if isinstance(det, Mapping):
            parts = det.get("signature_parts") or det.get("parts")
        else:
            parts = getattr(det, "signature_parts", None) or getattr(det, "parts", None)
        if isinstance(parts, Mapping):
            return parts
        return None


@dataclass(slots=True)
class IdentityTrackerV2:
    """Shadow tracker that evaluates identity assignments using the v2 pipeline."""

    cfg: IdentityConfig = field(default_factory=IdentityConfig)
    provider: Optional[FeatureProvider] = None
    resolver: Optional[IdentityResolver] = None
    sampler: GoodFrameSampler = field(init=False)
    runtime: IdentityRuntimeState = field(init=False)
    _controller: StrictBandsController = field(init=False)
    _signatures: Optional[Dict[str, ColorSignature]] = field(init=False, default=None)
    _delta_weights: ColorDeltaWeights = field(init=False)
    _last_decision: Optional[str] = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.provider = self.provider or DetectionDictFeatureProvider()
        self.resolver = self.resolver or IdentityResolver(self.cfg, self.provider)  # type: ignore[arg-type]
        self.sampler = GoodFrameSampler(self.cfg)
        self.runtime = IdentityRuntimeState()
        self._controller = StrictBandsController(self.cfg.u_delta)
        self._delta_weights = ColorDeltaWeights(
            part_weights=self.cfg.color_part_weights
        )

    def reset_round(self) -> None:
        self.sampler.reset()
        self._controller.reset()
        self.runtime = IdentityRuntimeState()
        self._signatures = None
        self._last_decision = None

    def process_frame(
        self,
        det_left: Any | None,
        det_right: Any | None,
        frame_width: float,
        frame_height: float,
        sampling_enabled: bool,
    ) -> None:
        if self.runtime.cooldown_left > 0:
            self.runtime.cooldown_left = max(0, self.runtime.cooldown_left - 1)

        if det_left is None or det_right is None:
            return

        if sampling_enabled:
            try:
                self.sampler.consider(det_left, det_right, frame_width, frame_height)
            except Exception:
                pass

        if self.sampler.enough():
            signatures = self._build_signatures()
            if signatures:
                self._signatures = signatures

        if (
            not self._signatures
            or "p1" not in self._signatures
            or "p2" not in self._signatures
        ):
            return

        sig_p1 = self._signatures["p1"]
        sig_p2 = self._signatures["p2"]
        delta = color_delta(sig_p1, sig_p2, self._delta_weights)
        strict_mode = self._controller.update(delta)
        locked = (not strict_mode) or self.sampler.full()

        self.runtime.strict_mode = strict_mode
        self.runtime.locked = locked or self.runtime.locked

        try:
            p1_det, p2_det, debug = self.resolver.resolve(  # type: ignore[arg-type,union-attr]
                det_left,
                det_right,
                sig_p1,
                sig_p2,
                strict_mode,
                frame_width,
                frame_height,
                self.runtime.cooldown_left,
            )
        except Exception:
            return

        self.runtime.p1_bbox = _extract_bbox(p1_det) or self.runtime.p1_bbox
        self.runtime.p2_bbox = _extract_bbox(p2_det) or self.runtime.p2_bbox

        decision = debug.get("decision")
        if decision is not None and decision != self._last_decision:
            self.runtime.cooldown_left = self.cfg.id_cooldown_frames
            self.runtime.last_flip_ts = time.time()
        self._last_decision = (
            decision if isinstance(decision, str) else self._last_decision
        )

        debug["locked"] = self.runtime.locked
        debug["strict_mode"] = strict_mode
        debug["delta_color"] = float(delta)
        debug["cooldown_left"] = float(self.runtime.cooldown_left)

        self.runtime.last_trace = debug

    def _build_signatures(self) -> Optional[Dict[str, ColorSignature]]:
        per_player: Dict[str, list[Mapping[str, Any]]] = {"p1": [], "p2": []}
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
        return signatures if len(signatures) == 2 else None
