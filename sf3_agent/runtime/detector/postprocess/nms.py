from __future__ import annotations
import numpy as np


def _iou(a, b):
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    inter_w = max(0.0, min(xa2, xb2) - max(xa1, xb1))
    inter_h = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    inter = inter_w * inter_h
    aa = max(0.0, (xa2 - xa1)) * max(0.0, (ya2 - ya1))
    bb = max(0.0, (xb2 - xb1)) * max(0.0, (yb2 - yb1))
    denom = aa + bb - inter + 1e-9
    return inter / denom


def nms_xyxy(xyxy, conf, cls_ids, conf_thr=0.25, iou_thr=0.45, max_det=300):
    xyxy = np.asarray(xyxy, dtype=np.float32)
    conf = np.asarray(conf, dtype=np.float32)
    cls_ids = np.asarray(cls_ids, dtype=np.int32)

    keep_mask = conf >= float(conf_thr)
    xyxy = xyxy[keep_mask]
    conf = conf[keep_mask]
    cls_ids = cls_ids[keep_mask]

    order = np.argsort(-conf)
    xyxy, conf, cls_ids = xyxy[order], conf[order], cls_ids[order]

    keep = []
    for i in range(xyxy.shape[0]):
        if len(keep) >= max_det:
            break
        ok = True
        for j in keep:
            if _iou(xyxy[i], xyxy[j]) > float(iou_thr):
                ok = False
                break
        if ok:
            keep.append(i)
    keep = np.array(keep, dtype=np.int32)
    return xyxy[keep], conf[keep], cls_ids[keep]
