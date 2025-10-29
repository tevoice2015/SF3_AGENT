from pathlib import Path

from sf3_agent.domain import Det
from sf3_agent.testing.detection_tracking_evaluation import AnnotationDataset
from sf3_agent.runtime.tracking import IdentityTracker, hs_hist_from_roi_bgr
from sf3_agent.runtime.main_loop import LoopConfig

root = Path("captures")
ds = AnnotationDataset(
    root, annotation_file="annotations.jsonl", character_filter="ken"
)
first_frame = next(iter(ds))
print("frame fields:", [attr for attr in dir(first_frame) if not attr.startswith("__")])
tracker = IdentityTracker()
tracker.set_perspective(True)
cfg = LoopConfig()

for idx, frame in enumerate(ds):
    if idx >= 12:
        break
    img = frame.load_image(root)
    x1, y1, x2, y2 = cfg.portrait_p1
    roi_p1 = img[y1:y2, x1:x2]
    x1, y1, x2, y2 = cfg.portrait_p2
    roi_p2 = img[y1:y2, x1:x2]
    face_p1 = hs_hist_from_roi_bgr(roi_p1)
    face_p2 = hs_hist_from_roi_bgr(roi_p2)
    dets = []
    gt_order = []
    for fighter in frame.fighters:
        bb = tuple(int(v) for v in fighter.bbox)
        x, y, w, h = bb
        dets.append(
            Det(
                id=None,
                cls="fighter",
                xyxy=(x, y, x + w, y + h),
                conf=0.99,
            )
        )
        gt_order.append(fighter.identity)
    dets.sort(key=lambda d: d.xyxy[0])
    tracker.set_frame(img)
    tracker.set_face_histograms(face_p1, face_p2)
    tracker.step(frame.frame_index, dets)
    bb_p1, bb_p2, inited = tracker.bb_p1, tracker.bb_p2, tracker.inited
    trace = tracker.last_trace
    # print(idx, frame.frame_index, gt_order, [d['bb'] for d in dets],
    #   (bb_p1, bb_p2, inited), trace.get('decision'),
    #   trace.get('anchor_force_swap'), trace.get('portrait_swap'),
    #   trace.get('gap_h0'), trace.get('swap_gap'))
    print(
        idx,
        frame.frame_index,
        gt_order,
        [tuple(int(v) for v in d.xyxy) for d in dets],
        (bb_p1, bb_p2, inited),
        trace.get("decision"),
        trace.get("anchor_pre_swap"),
        trace.get("instant_swap"),
        trace.get("gap_h0"),
        trace.get("swap_gap"),
        trace.get("switch_count"),
        round(trace.get("cooldown_remaining", 0.0), 3),
    )
