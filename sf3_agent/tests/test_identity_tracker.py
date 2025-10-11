import numpy as np

from sf3_agent.runtime.tracker import IdentityTracker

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


def test_identity_tracker_reanchors_after_uncertainty() -> None:
    tracker = IdentityTracker()
    tracker.set_perspective(True)

    detections = [
        {"bb": LEFT_BB, "conf": 0.99, "cls": "fighter", "cls_id": 0},
        {"bb": RIGHT_BB, "conf": 0.98, "cls": "fighter", "cls_id": 0},
    ]

    frame_original = _make_frame(SELF_COLORS, OPP_COLORS)
    for _ in range(tracker.cfg.anchor_samples_min):
        tracker.update(frame_original, detections, None, None)

    assert tracker.inited is True
    tracker.update(frame_original, detections, None, None)
    assert tracker.last_trace.get("decision") in {"keep", "freeze", "pending"}
    assert tracker.bb_p1 == LEFT_BB

    frame_swapped = _make_frame(OPP_COLORS, SELF_COLORS)
    for _ in range(tracker.cfg.reanchor_trigger_frames):
        tracker.update(frame_swapped, detections, None, None)

    trace = tracker.last_trace
    assert trace.get("decision") == "switch" or trace.get("switch_count", 0) >= 1
    assert tracker.bb_p1 == RIGHT_BB
    assert trace.get("switch_count") == 1
    assert trace.get("uncertain_streak") == 0
