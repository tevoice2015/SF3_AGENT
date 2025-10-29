from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from pathlib import Path

import cv2
import numpy as np
import time

from sf3_agent import dbg
from sf3_agent.state import Det, TrackingSnapshot, DetectionSnapshot
from sf3_agent.ports.identity import IdentityTrackerPort
from sf3_agent.ports.vision import FrameCapture, Detector as VisionDetector
from sf3_agent.runtime.frame_pipeline import (
    HUDProcessingResult,
    RuntimeStateBundle,
    build_state_bundle,
)
from sf3_agent.runtime.tracking.legacy_telemetry_adapter import to_legacy_trace


Rect = Tuple[int, int, int, int]


@dataclass(frozen=True)
class CaptureResult:
    frame: np.ndarray
    vis: np.ndarray
    width: int
    height: int
    resized: bool


@dataclass(frozen=True)
class FaceHistograms:
    p1: Any
    p2: Any


@dataclass(frozen=True)
class DetectionArtifacts:
    snapshot: DetectionSnapshot
    domain_dets: List[Det]
    fighter_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]]
    dets: List[Tuple[Rect, float]]
    dets_all: List[Dict[str, Any]]
    proj_dets: List[Tuple[Rect, float]]
    detect_time_ms: float = 0.0


@dataclass(frozen=True)
class TrackingArtifacts:
    domain_snapshot: TrackingSnapshot
    identity_trace: Dict[str, Any]
    legacy_trace_norm: Optional[Dict[str, Any]]
    bbox_p1: Optional[Rect]
    bbox_p2: Optional[Rect]
    inited: bool
    tracker_ready: bool
    palette_locked: bool
    tracking_time_ms: float


@dataclass(frozen=True)
class PipelineOutput:
    frame_index: int
    timestamp: float
    capture: CaptureResult
    vis: np.ndarray
    face_hist: FaceHistograms
    hud_result: HUDProcessingResult
    detection: DetectionArtifacts
    tracking: TrackingArtifacts
    projectiles: Sequence[Dict[str, Any]]
    state_bundle: RuntimeStateBundle
    shadow_trace_norm: Optional[Dict[str, Any]]
    round_just_started: bool
    sampling_ready: bool
    hud_time_ms: float = 0.0
    state_time_ms: float = 0.0


class VisionPipeline:
    def __init__(
        self,
        *,
        capture: FrameCapture,
        hud_processor: Any,
        face_hist_fn: Callable[[np.ndarray], Any],
        detector: VisionDetector,
        tracker: IdentityTrackerPort,
        tracker_shadow: Any,
        projectile_tracker: Any,
        cfg,
        proj_classes: Iterable[str],
        round_gate,
    ) -> None:
        self.capture = capture
        self.hud_processor = hud_processor
        self.face_hist_fn = face_hist_fn
        self.detector = detector
        self.tracker = tracker
        self.tracker_shadow = tracker_shadow
        self.projectile_tracker = projectile_tracker
        self.cfg = cfg
        self.proj_classes = tuple(str(x).strip().lower() for x in proj_classes)
        self.round_gate = round_gate
        self._hooks: list[Callable[[PipelineOutput], None]] = []
        self._debug_save_counter = 0

    def add_hook(self, hook: Callable[[PipelineOutput], None]) -> None:
        self._hooks.append(hook)

    def run(
        self, frame_idx: int, timestamp: float, shadow_divergence_count: int = 0
    ) -> PipelineOutput:
        capture_data = capture_frame(self.capture, self.cfg)
        vis = capture_data.vis

        face_hist = compute_face_histograms(vis, self.cfg, self.face_hist_fn)

        t_hud_0 = time.time()
        hud_result = self.hud_processor.process(vis, timestamp)
        hud_time_ms = (time.time() - t_hud_0) * 1000.0
        hud_snapshot = hud_result.hud_snapshot

        self.round_gate.update(vis, hud_snapshot)
        round_just_started = self.round_gate.round_just_started()
        sampling_ready = self.round_gate.sampling_enabled()

        if round_just_started:
            reset_round = getattr(self.tracker, "reset_round", None)
            if callable(reset_round):
                try:
                    reset_round()
                except Exception:
                    pass
            if self.tracker_shadow is not None:
                try:
                    self.tracker_shadow.reset_round()
                except Exception:
                    pass

        detection = detect_objects(self.detector, vis, self.proj_classes)
        dbg.cat("info_elena").every(1).log(
            "detect",
            frame=frame_idx,
            dets=len(detection.domain_dets),
            boxes=[det.xyxy for det in detection.domain_dets[:2]],
            conf=[det.conf for det in detection.domain_dets[:2]],
        )
        if len(detection.domain_dets) < 2 and self._debug_save_counter < 5:
            try:
                out_dir = Path("runs") / "debug_frames"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"frame_{frame_idx:04d}.png"
                cv2.imwrite(str(out_path), vis)
                dbg.cat("info_elena").every(1).log(
                    "saved_frame", path=str(out_path), dets=len(detection.domain_dets)
                )
                self._debug_save_counter += 1
            except Exception:
                pass

        shadow_trace_norm = update_shadow_tracker(
            self.tracker_shadow,
            detection,
            (self.cfg.base_w, self.cfg.base_h),
            sampling_ready,
        )
        maybe_feed_tracker(
            self.tracker, detection, (self.cfg.base_w, self.cfg.base_h), sampling_ready
        )
        dbg.cat("info_elena").every(1).log(
            "tracker_in",
            frame=frame_idx,
            sampling_ready=bool(sampling_ready),
            dets=len(detection.domain_dets),
        )

        tracking = run_tracking(
            self.tracker,
            vis=vis,
            face_hist=face_hist,
            frame_idx=frame_idx,
            domain_dets=detection.domain_dets,
        )
        dbg.cat("info_elena").every(1).log(
            "tracker_out",
            frame=frame_idx,
            bbox_p1=tracking.bbox_p1,
            bbox_p2=tracking.bbox_p2,
            identity_decision=(
                tracking.identity_trace.get("decision")
                if isinstance(tracking.identity_trace, dict)
                else None
            ),
        )

        projectiles = track_projectiles(self.projectile_tracker, detection.proj_dets)

        t_state_0 = time.time()
        state_bundle = build_state_bundle(
            frame_index=frame_idx,
            timestamp=timestamp,
            base_size=(self.cfg.base_w, self.cfg.base_h),
            cfg=self.cfg,
            hud_result=hud_result,
            detection_snapshot=detection.snapshot,
            domain_dets=detection.domain_dets,
            tracking_snapshot=tracking.domain_snapshot,
            tracker_bbox_p1=tracking.bbox_p1,
            tracker_bbox_p2=tracking.bbox_p2,
            tracker_inited=tracking.inited,
            tracker_ready=tracking.tracker_ready,
            tracker_palette_locked=tracking.palette_locked,
            identity_trace=tracking.identity_trace,
            projectile_tracks=projectiles,
            proj_classes=self.proj_classes,
            shadow_trace_norm=shadow_trace_norm,
            shadow_divergence_count=shadow_divergence_count,
        )
        state_time_ms = (time.time() - t_state_0) * 1000.0

        output = PipelineOutput(
            frame_index=frame_idx,
            timestamp=timestamp,
            capture=capture_data,
            vis=vis,
            face_hist=face_hist,
            hud_result=hud_result,
            detection=detection,
            tracking=tracking,
            projectiles=projectiles,
            state_bundle=state_bundle,
            shadow_trace_norm=shadow_trace_norm,
            round_just_started=round_just_started,
            sampling_ready=sampling_ready,
            hud_time_ms=hud_time_ms,
            state_time_ms=state_time_ms,
        )
        for hook in list(self._hooks):
            try:
                hook(output)
            except Exception:
                pass
        return output


def capture_frame(capture: FrameCapture, cfg) -> CaptureResult:
    base_w, base_h = cfg.base_w, cfg.base_h
    frame, w, h = capture.grab_client()
    resized = (w, h) != (base_w, base_h)
    if resized:
        vis = cv2.resize(
            frame, (base_w, base_h), interpolation=cv2.INTER_NEAREST
        ).copy()
        if cfg.debug:
            warn = (
                f"CLIENTE {w}x{h} != {base_w}x{base_h}. Ajusta FBNeo a 1x sin bordes."
            )
            cv2.putText(
                vis,
                warn,
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
    else:
        vis = frame.copy()
    return CaptureResult(
        frame=frame, vis=vis, width=int(w), height=int(h), resized=resized
    )


def compute_face_histograms(
    vis: np.ndarray, cfg, face_hist_from_roi_bgr: Callable[[np.ndarray], Any]
) -> FaceHistograms:
    x1, y1, x2, y2 = cfg.portrait_p1
    face_p1 = face_hist_from_roi_bgr(vis[y1:y2, x1:x2])
    x1, y1, x2, y2 = cfg.portrait_p2
    face_p2 = face_hist_from_roi_bgr(vis[y1:y2, x1:x2])
    return FaceHistograms(p1=face_p1, p2=face_p2)


def detect_objects(
    detector: VisionDetector,
    vis: np.ndarray,
    proj_classes: Iterable[str],
) -> DetectionArtifacts:
    t0 = time.time()
    dets = detector.detect(vis)
    try:
        dets_all = detector.detect_all(vis)
    except Exception:
        dets_all = []
    det_time_ms = (time.time() - t0) * 1000.0

    norm_proj = {str(x).strip().lower() for x in proj_classes if str(x).strip()}

    proj_dets = [
        (tuple(d["bb"]), float(d["conf"]))
        for d in dets_all
        if (d.get("bb") or d.get("bbox"))
        and (
            str(d.get("cls", "")).lower() in norm_proj
            or str(d.get("cls_id", "")).lower() in norm_proj
        )
    ]

    fighter_entries = [
        entry
        for entry in dets_all
        if str(entry.get("cls", "")).lower() == "fighter"
        and (entry.get("bb") or entry.get("bbox"))
    ]

    fighter_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
    if len(fighter_entries) >= 2:
        top2 = sorted(
            fighter_entries, key=lambda e: float(e.get("conf", 0.0)), reverse=True
        )[:2]

        def _center_x(entry: Dict[str, Any]) -> float:
            bb = entry.get("bb") or entry.get("bbox")
            if not bb or len(bb) < 4:
                return 0.0
            x, w = float(bb[0]), float(bb[2])
            return x + w / 2.0

        top2.sort(key=_center_x)
        fighter_pair = (top2[0], top2[1])

    det_objects: List[Det] = []
    for entry in dets_all:
        cls_name = str(entry.get("cls", "")).lower()
        if cls_name not in {"fighter", "projectile"}:
            continue
        bb = entry.get("bb") or entry.get("bbox")
        if not bb or len(bb) < 4:
            continue
        x, y, w, h = bb[:4]
        xyxy = (
            int(round(x)),
            int(round(y)),
            int(round(x + w)),
            int(round(y + h)),
        )
        det_objects.append(
            Det(
                id=None,
                cls="projectile" if cls_name == "projectile" else "fighter",
                xyxy=xyxy,
                conf=float(entry.get("conf", 0.0)),
            )
        )

    if not det_objects:
        for bb, conf in dets or []:
            x, y, w, h = bb
            xyxy = (
                int(round(x)),
                int(round(y)),
                int(round(x + w)),
                int(round(y + h)),
            )
            det_objects.append(Det(id=None, cls="fighter", xyxy=xyxy, conf=float(conf)))

    if fighter_pair is None and not fighter_entries and dets and len(dets) >= 2:
        legacy_sorted = sorted(dets, key=lambda dc: float(dc[1]), reverse=True)[:2]

        def _legacy_to_entry(item: Tuple[Rect, float]) -> Dict[str, Any]:
            (bx, by, bw, bh), conf = item
            return {"bb": (bx, by, bw, bh), "conf": conf, "cls": "fighter"}

        fallback = list(map(_legacy_to_entry, legacy_sorted))
        if len(fallback) == 2:
            fallback.sort(key=lambda e: float(e["bb"][0]))
            fighter_pair = (fallback[0], fallback[1])

    snapshot = DetectionSnapshot(
        fighters=tuple(dets or []),
        all_objects=tuple(dets_all or []),
        projectile_candidates=tuple(proj_dets or []),
        projectile_tracks=tuple(),
        projectile_classes=frozenset({str(x).lower() for x in proj_classes}),
    )
    return DetectionArtifacts(
        snapshot=snapshot,
        domain_dets=det_objects,
        fighter_pair=fighter_pair,
        dets=list(dets or []),
        dets_all=list(dets_all or []),
        proj_dets=list(proj_dets or []),
        detect_time_ms=det_time_ms,
    )


def maybe_feed_tracker(
    tracker: IdentityTrackerPort,
    detection: DetectionArtifacts,
    base_size: Tuple[int, int],
    sampling_ready: bool,
) -> None:
    if not sampling_ready or detection.fighter_pair is None:
        return
    feed_fn = getattr(tracker, "feed", None)
    if not callable(feed_fn):
        return
    try:
        feed_fn(
            detection.fighter_pair[0],
            detection.fighter_pair[1],
            base_size[0],
            base_size[1],
            sampling_enabled=sampling_ready,
        )
    except Exception:
        return


def update_shadow_tracker(
    tracker_shadow,
    detection: DetectionArtifacts,
    base_size: Tuple[int, int],
    sampling_ready: bool,
) -> Optional[Dict[str, Any]]:
    if tracker_shadow is None:
        return None
    left_det = detection.fighter_pair[0] if detection.fighter_pair else None
    right_det = detection.fighter_pair[1] if detection.fighter_pair else None
    try:
        tracker_shadow.process_frame(
            left_det, right_det, base_size[0], base_size[1], sampling_ready  # type: ignore[attr-defined]
        )
    except Exception:
        pass
    shadow_trace = (
        getattr(getattr(tracker_shadow, "runtime", None), "last_trace", {}) or {}
    )
    if not shadow_trace:
        return None
    return to_legacy_trace(shadow_trace)


def run_tracking(
    tracker: IdentityTrackerPort,
    vis: np.ndarray,
    face_hist: FaceHistograms,
    frame_idx: int,
    domain_dets: Sequence[Det],
) -> TrackingArtifacts:
    t0 = time.time()
    tracker.set_frame(vis)
    tracker.set_face_histograms(face_hist.p1, face_hist.p2)
    domain_snapshot = tracker.step(frame_idx, list(domain_dets))
    t_track_ms = (time.time() - t0) * 1000.0

    identity_trace = getattr(tracker, "last_trace", {}) or {}
    legacy_trace_norm = to_legacy_trace(identity_trace) if identity_trace else None

    tracker_ready = False
    if hasattr(tracker, "ready_for_policy"):
        try:
            tracker_ready = bool(tracker.ready_for_policy())
        except Exception:
            tracker_ready = False

    return TrackingArtifacts(
        domain_snapshot=domain_snapshot,
        identity_trace=identity_trace,
        legacy_trace_norm=legacy_trace_norm,
        bbox_p1=getattr(tracker, "bb_p1", None),
        bbox_p2=getattr(tracker, "bb_p2", None),
        inited=bool(getattr(tracker, "inited", False)),
        tracker_ready=tracker_ready,
        palette_locked=bool(getattr(tracker, "palette_locked", False)),
        tracking_time_ms=t_track_ms,
    )


def track_projectiles(projectile_tracker, proj_dets: Sequence[Tuple[Rect, float]]):
    if projectile_tracker is None:
        return []
    return projectile_tracker.update(proj_dets)
