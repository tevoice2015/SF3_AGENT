from types import SimpleNamespace

import numpy as np
import pytest

from sf3_agent.state import Det, TrackingSnapshot
from sf3_agent.runtime.frame_pipeline import HUDProcessingResult, build_state_bundle
from sf3_agent.runtime.game_state import HUDSnapshot, DetectionSnapshot
from sf3_agent.runtime.loop_pipeline import (
    CaptureResult,
    DetectionArtifacts,
    TrackingArtifacts,
    VisionPipeline,
    capture_frame,
    compute_face_histograms,
    detect_objects,
    maybe_feed_tracker,
    run_tracking,
    track_projectiles,
    update_shadow_tracker,
)


class DummyCapture:
    def __init__(self, frame, width, height):
        self._frame = frame
        self._width = width
        self._height = height

    def grab_client(self):
        return self._frame.copy(), self._width, self._height


class DummyDetector:
    def __init__(self, detect_out, detect_all_out):
        self.detect_out = detect_out
        self.detect_all_out = detect_all_out

    def detect(self, vis):
        return list(self.detect_out)

    def detect_all(self, vis):
        return list(self.detect_all_out)


class DummyTracker:
    def __init__(self, snapshot, last_trace, ready=True):
        self.snapshot = snapshot
        self.last_trace = last_trace
        self.bb_p1 = (0, 0, 10, 10)
        self.bb_p2 = (30, 0, 10, 10)
        self.inited = True
        self.palette_locked = True
        self._ready = ready
        self.set_frame_args = None
        self.face_hist_args = None

    def set_frame(self, vis):
        self.set_frame_args = vis

    def set_face_histograms(self, p1, p2):
        self.face_hist_args = (p1, p2)

    def step(self, frame_idx, dets):
        self.step_args = (frame_idx, list(dets))
        return self.snapshot

    def ready_for_policy(self):
        return self._ready


class DummyProjectileTracker:
    def __init__(self):
        self.calls = []
        self.result = [{"id": 1}]

    def update(self, proj_dets):
        self.calls.append(list(proj_dets))
        return list(self.result)


class DummyShadowTracker:
    def __init__(self):
        self.calls = []
        self.runtime = SimpleNamespace(
            last_trace={"decision": "keep", "mix_h1": 0.5, "mix_h2": 0.25}
        )

    def process_frame(self, left, right, w, h, sampling_ready):
        self.calls.append((left, right, w, h, sampling_ready))


class StubRoundGate:
    def update(self, vis, hud):
        return None

    def round_just_started(self) -> bool:
        return False

    def sampling_enabled(self) -> bool:
        return True


def _make_cfg(**overrides):
    defaults = dict(
        base_w=16,
        base_h=16,
        debug=False,
        portrait_p1=(0, 0, 4, 4),
        portrait_p2=(4, 0, 8, 4),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_hud_processing_result():
    hud_snapshot = HUDSnapshot(
        hp_p1=90.0,
        hp_p2=80.0,
        meter_p1=1.0,
        meter_p2=2.0,
        meter_raw_p1=1.1,
        meter_raw_p2=2.2,
        meter_presence_p1=(1, 0, 1),
        meter_presence_p2=(0, 1, 1),
        stock_ge1_p1=True,
        stock_ge1_p2=False,
        hp_drop_p1=5.0,
        hp_drop_p2=0.0,
        meter_gain_p1=0.3,
        meter_gain_p2=0.5,
        recent_hit_on_p1=False,
        recent_hit_on_p2=True,
    )
    zeros = np.zeros((4, 4, 3), dtype=np.uint8)
    return HUDProcessingResult(
        hud_snapshot=hud_snapshot,
        roi_hp_p1=zeros,
        roi_hp_p2=zeros,
        roi_meter_p1=zeros,
        roi_meter_p2=zeros,
        roi_digit_p1=zeros,
        roi_digit_p2=zeros,
        meter_presence_p1=(1, 0, 1),
        meter_presence_p2=(0, 1, 1),
    )


def test_capture_frame_without_resize():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    cfg = _make_cfg(base_w=8, base_h=8)
    capture = DummyCapture(frame, 8, 8)

    result = capture_frame(capture, cfg)

    assert isinstance(result, CaptureResult)
    assert result.resized is False
    assert result.vis.shape == (8, 8, 3)
    assert np.array_equal(result.vis, frame)


def test_capture_frame_with_resize():
    frame = np.zeros((12, 12, 3), dtype=np.uint8)
    cfg = _make_cfg(base_w=8, base_h=8)
    capture = DummyCapture(frame, 12, 12)

    result = capture_frame(capture, cfg)

    assert result.resized is True
    assert result.vis.shape == (8, 8, 3)


def test_compute_face_histograms_extracts_regions():
    vis = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    cfg = _make_cfg(portrait_p1=(0, 0, 2, 2), portrait_p2=(2, 0, 4, 2))
    calls = []

    def fake_hist(roi):
        calls.append(roi.copy())
        return roi.sum()

    result = compute_face_histograms(vis, cfg, fake_hist)

    assert len(calls) == 2
    assert result.p1 == calls[0].sum()
    assert result.p2 == calls[1].sum()


def test_detect_objects_converts_to_domain_and_filters_projectiles():
    detect_out = [((0, 0, 10, 10), 0.9)]
    detect_all_out = [
        {"cls": "fighter", "bb": (0, 0, 10, 10), "conf": 0.9},
        {"cls": "fighter", "bb": (100, 0, 10, 10), "conf": 0.8},
        {"cls": "projectile", "bb": (50, 50, 5, 5), "conf": 0.7},
    ]
    detector = DummyDetector(detect_out, detect_all_out)

    artifacts = detect_objects(
        detector, np.zeros((16, 16, 3), dtype=np.uint8), {"projectile", "99"}
    )

    assert len(artifacts.dets_all) == 3
    assert len(artifacts.domain_dets) == 3
    projectile_entries = [d for d in artifacts.domain_dets if d.cls == "projectile"]
    assert len(projectile_entries) == 1
    assert len(artifacts.proj_dets) == 1
    assert artifacts.fighter_pair is not None
    left, right = artifacts.fighter_pair
    assert left["bb"][0] < right["bb"][0]


def test_maybe_feed_tracker_invokes_feed_when_ready():
    class FeedTracker:
        def __init__(self):
            self.calls = []

        def feed(self, left, right, w, h, *, sampling_enabled=True):
            self.calls.append((left, right, w, h, sampling_enabled))

    detection = DetectionArtifacts(
        snapshot=DetectionSnapshot(
            fighters=tuple(),
            all_objects=tuple(),
            projectile_candidates=tuple(),
            projectile_tracks=tuple(),
            projectile_classes=frozenset(),
        ),
        domain_dets=[],
        fighter_pair=({"bb": (0, 0, 10, 10)}, {"bb": (20, 0, 10, 10)}),
        dets=[],
        dets_all=[],
        proj_dets=[],
    )
    tracker = FeedTracker()

    maybe_feed_tracker(tracker, detection, (100, 50), sampling_ready=True)
    assert len(tracker.calls) == 1
    assert tracker.calls[0][2:4] == (100, 50)
    assert tracker.calls[0][4] is True

    maybe_feed_tracker(tracker, detection, (100, 50), sampling_ready=False)
    assert len(tracker.calls) == 1  # unchanged


def test_update_shadow_tracker_returns_legacy_trace():
    detection = DetectionArtifacts(
        snapshot=DetectionSnapshot(
            fighters=tuple(),
            all_objects=tuple(),
            projectile_candidates=tuple(),
            projectile_tracks=tuple(),
            projectile_classes=frozenset(),
        ),
        domain_dets=[],
        fighter_pair=(None, None),
        dets=[],
        dets_all=[],
        proj_dets=[],
    )
    shadow = DummyShadowTracker()

    legacy_trace = update_shadow_tracker(
        shadow, detection, (128, 96), sampling_ready=True
    )

    assert shadow.calls
    assert legacy_trace["decision"] == "keep"
    assert legacy_trace["gap"] == pytest.approx(0.25)


def test_run_tracking_produces_artifacts():
    snapshot = TrackingSnapshot(frame_idx=1, tracks=[], lost_ids=None, new_ids=None)
    identity_trace = {
        "decision": "keep",
        "identity_confidence": 0.8,
        "uncertain_streak": 2,
    }
    tracker = DummyTracker(snapshot=snapshot, last_trace=identity_trace, ready=True)

    artifacts = run_tracking(
        tracker,
        np.zeros((8, 8, 3), dtype=np.uint8),
        SimpleNamespace(p1=1, p2=2),
        frame_idx=42,
        domain_dets=[],
    )

    assert artifacts.domain_snapshot is snapshot
    assert artifacts.identity_trace == identity_trace
    assert artifacts.legacy_trace_norm["decision"] == "keep"
    assert artifacts.tracker_ready is True
    assert artifacts.tracking_time_ms >= 0
    assert tracker.step_args[0] == 42
    assert tracker.set_frame_args is not None
    assert tracker.face_hist_args == (1, 2)


def test_track_projectiles_delegates_to_tracker():
    tracker = DummyProjectileTracker()
    proj_dets = [((1, 2, 3, 4), 0.5)]

    result = track_projectiles(tracker, proj_dets)

    assert tracker.calls == [proj_dets]
    assert result == tracker.result


def test_track_projectiles_returns_empty_when_tracker_missing():
    assert track_projectiles(None, [((1, 2, 3, 4), 0.5)]) == []


def test_build_state_bundle_creates_game_state():
    detection = DetectionArtifacts(
        snapshot=DetectionSnapshot(
            fighters=tuple([((0, 0, 10, 10), 0.9)]),
            all_objects=tuple([{"cls": "fighter", "bb": (0, 0, 10, 10), "conf": 0.9}]),
            projectile_candidates=tuple([((5, 5, 4, 4), 0.4)]),
            projectile_tracks=tuple(),
            projectile_classes=frozenset({"projectile", "3"}),
        ),
        domain_dets=[Det(id=None, cls="fighter", xyxy=(0, 0, 10, 10), conf=0.9)],
        fighter_pair=None,
        dets=[((0, 0, 10, 10), 0.9)],
        dets_all=[{"cls": "fighter", "bb": (0, 0, 10, 10), "conf": 0.9}],
        proj_dets=[((5, 5, 4, 4), 0.4)],
    )
    tracking_snapshot = TrackingSnapshot(
        frame_idx=1, tracks=[], lost_ids=None, new_ids=None
    )
    identity_trace = {
        "decision": "keep",
        "gap_h0": 0.2,
        "swap_gap": 0.1,
        "score_h0": 0.5,
        "score_h1": 0.4,
        "uncertain_streak": 3,
        "freeze": False,
        "switch_count": 1,
        "cooldown_remaining": 4.5,
        "time_since_last_switch": 2.0,
        "pair_iou": 0.7,
        "anchors_ready": True,
        "identity_confidence": 0.85,
    }
    tracking = TrackingArtifacts(
        domain_snapshot=tracking_snapshot,
        identity_trace=identity_trace,
        legacy_trace_norm={"decision": "keep"},
        bbox_p1=(0, 0, 10, 10),
        bbox_p2=(10, 0, 10, 10),
        inited=True,
        tracker_ready=True,
        palette_locked=True,
        tracking_time_ms=1.5,
    )
    hud_result = _make_hud_processing_result()
    projectiles = [
        {
            "id": 7,
            "cx": 10.0,
            "cy": 5.0,
            "vx": 1.0,
            "vy": 0.0,
            "bb": (1, 1, 3, 3),
            "age": 2,
        },
    ]
    cfg = _make_cfg()

    bundle = build_state_bundle(
        frame_index=21,
        timestamp=123.456,
        base_size=(cfg.base_w, cfg.base_h),
        cfg=cfg,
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
        proj_classes={"Projectile", "3"},
        shadow_trace_norm={"decision": "keep"},
        shadow_divergence_count=2,
    )

    state = bundle.state
    assert state.frame_index == 21
    assert state.tracking.cxcywh_p1 == (5.0, 5.0, 10.0, 10.0)
    assert state.detections.projectile_classes == frozenset({"projectile", "3"})
    assert len(state.detections.projectile_tracks) == 1
    assert state.detections.projectile_tracks[0].id == 7
    assert bundle.observation.hud.p1_life == 90
    assert bundle.identity_extras["shadow_divergences"] == 2
    assert "domain_observation" in bundle.identity_extras
    assert "id_decision" in bundle.identity_extras
    assert state.tracking.identity_confidence == 0.85


def test_pipeline_hook_receives_output():
    cfg = _make_cfg()

    class StubHUDProcessor:
        def process(self, vis, ts):
            return _make_hud_processing_result()

    tracker_snapshot = TrackingSnapshot(
        frame_idx=1, tracks=[], lost_ids=None, new_ids=None
    )
    tracker = DummyTracker(snapshot=tracker_snapshot, last_trace={}, ready=True)

    pipeline = VisionPipeline(
        capture=DummyCapture(
            np.zeros((cfg.base_h, cfg.base_w, 3), dtype=np.uint8),
            cfg.base_w,
            cfg.base_h,
        ),
        hud_processor=StubHUDProcessor(),
        face_hist_fn=lambda roi: 0,
        detector=DummyDetector([], []),
        tracker=tracker,
        tracker_shadow=None,
        projectile_tracker=DummyProjectileTracker(),
        cfg=cfg,
        proj_classes={"projectile"},
        round_gate=StubRoundGate(),
    )

    recorded: list[int] = []

    def hook(output):
        recorded.append(output.frame_index)

    pipeline.add_hook(hook)

    output = pipeline.run(frame_idx=7, timestamp=123.0)
    assert output.frame_index == 7
    assert recorded == [7]
