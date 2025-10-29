import numpy as np

from sf3_agent.domain import Det
from sf3_agent.runtime.tracking import IdentityTracker, IdentityTrackerConfig

FRAME_H = 160
FRAME_W = 256
LEFT_BB = (24, 32, 64, 96)
RIGHT_BB = (FRAME_W - 88, 32, 64, 96)

SELF_COLORS = {
    "torso": (0, 0, 255),  # red (BGR)
    "pants": (255, 0, 0),  # blue
    "fine": (0, 255, 255),  # yellow
}

OPP_COLORS = {
    "torso": (0, 255, 0),  # green
    "pants": (0, 255, 255),  # cyan
    "fine": (255, 255, 0),  # light blue
}


def _paint_fighter(
    frame: np.ndarray,
    bb: tuple[int, int, int, int],
    colors: dict[str, tuple[int, int, int]],
) -> None:
    x, y, w, h = bb
    frame[y : y + h, x : x + w] = (0, 0, 0)
    pants_top = y + int(0.55 * h)
    pants_bottom = y + int(0.96 * h)
    frame[pants_top:pants_bottom, x : x + w] = colors["pants"]
    torso_top = y + int(0.18 * h)
    torso_bottom = y + int(0.60 * h)
    frame[torso_top:torso_bottom, x : x + w] = colors["torso"]
    fine_bottom = y + int(0.26 * h)
    frame[y:fine_bottom, x : x + w] = colors["fine"]


def _make_frame(
    main_colors: dict[str, tuple[int, int, int]],
    opp_colors: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    _paint_fighter(frame, LEFT_BB, main_colors)
    _paint_fighter(frame, RIGHT_BB, opp_colors)
    return frame


def _xywh_to_xyxy(bb: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, w, h = bb
    return (x, y, x + w, y + h)


def test_identity_tracker_reanchors_after_uncertainty() -> None:
    tracker = IdentityTracker(
        IdentityTrackerConfig(
            round_start_grace=0,
            cooldown_frames=2,
            flip_guard_frames=1,
            freeze_frames=0,
            freeze_iou=1.1,
            assoc_alpha=0.0,
            assoc_beta=2.0,
            assoc_gamma=0.0,
        )
    )
    tracker.set_perspective(True)

    detections = [
        Det(id=None, cls="fighter", xyxy=_xywh_to_xyxy(LEFT_BB), conf=0.99),
        Det(id=None, cls="fighter", xyxy=_xywh_to_xyxy(RIGHT_BB), conf=0.98),
    ]

    frame_original = _make_frame(SELF_COLORS, OPP_COLORS)
    tracker.set_frame(frame_original)
    tracker.step(0, detections)

    assert tracker.inited is True
    assert tracker.bb_p1 == LEFT_BB
    assert tracker.last_trace.get("decision") == "keep"

    frame_swapped = _make_frame(OPP_COLORS, SELF_COLORS)
    swapped_snapshot = None
    swap_detections = [
        Det(id=None, cls="fighter", xyxy=_xywh_to_xyxy(RIGHT_BB), conf=0.99),
        Det(id=None, cls="fighter", xyxy=_xywh_to_xyxy(LEFT_BB), conf=0.98),
    ]
    for frame_idx in range(1, 30):
        tracker.set_frame(frame_swapped)
        swapped_snapshot = tracker.step(frame_idx, swap_detections)
        if tracker.bb_p1 == RIGHT_BB:
            break

    assert tracker.bb_p1 == RIGHT_BB
    assert tracker.last_trace.get("decision") in {"swap", "keep", "freeze_keep"}
    assert tracker.last_trace.get("swap_count", 0) >= 0
    assert swapped_snapshot is not None
    tracks = {track.cls: track for track in swapped_snapshot.tracks}
    assert "p1" in tracks and "p2" in tracks
    assert tracks["p1"].xyxy == _xywh_to_xyxy(tracker.bb_p1)
