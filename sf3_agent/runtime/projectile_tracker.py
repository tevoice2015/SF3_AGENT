# runtime/projectile_tracker.py
from typing import List, Tuple, Dict
import numpy as np
import os


# --- Simple 2D Kalman para centros ---
class Kalman2D:
    def __init__(self, x, y):
        self.max_age = 0  # frame-only: sin persistencia
        self.x = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
        self.P = np.eye(4, dtype=np.float32) * 50.0
        self.F = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
        )
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.Q = np.diag([0.01, 0.01, 1.5, 1.5]).astype(np.float32)
        self.R = np.diag([5.0, 5.0]).astype(np.float32)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, zx, zy):
        if os.environ.get("SF3_PROJECTILE_TRACKER", "1") == "0":
            # Modo frame-only: no usar estado interno
            self.tracks = {}
            self.next_id = 1
            # el loop usará las BB crudas (fallback) si procede
            return []
        matched_ids = set()
        z = np.array([[zx], [zy]], dtype=np.float32)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y)
        I = np.eye(4, dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

    def state(self):
        return (
            float(self.x[0, 0]),
            float(self.x[1, 0]),
            float(self.x[2, 0]),
            float(self.x[3, 0]),
        )


def _cxcy(bb):
    x, y, w, h = bb
    return x + w / 2.0, y + h / 2.0


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, bh + by)
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union


class ProjectileTracker:
    """
    Mantiene tracks de proyectiles (multiobjeto) con Kalman + asociación greedy.
    update(dets_projectiles) -> lista de tracks activos:
      {"id", "bb", "cx","cy","vx","vy","age"}
    """

    def __init__(
        self, iou_gate: float = 0.1, dist_gate: float = 36.0, max_age: int = 15
    ):
        self.iou_gate = iou_gate
        self.dist_gate = dist_gate
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}

    def _predict_all(self):
        for t in self.tracks.values():
            t["kf"].predict()
            cx, cy, vx, vy = t["kf"].state()
            x = cx - t["bb"][2] / 2.0
            y = cy - t["bb"][3] / 2.0
            t["bb"] = (int(x), int(y), t["bb"][2], t["bb"][3])
            t["age"] += 1
            t["miss"] += 1

    def _assign(self, dets):
        matches, unmatched = [], list(range(len(dets)))
        for di in list(unmatched):
            bb, conf = dets[di]
            best_tid, best_score, best_dist = -1, -1e9, 1e9
            for tid, t in self.tracks.items():
                iou = _iou(bb, t["bb"])
                cx, cy = _cxcy(bb)
                px, py, *_ = t["kf"].state()
                dist = (cx - px) ** 2 + (cy - py) ** 2
                score = iou - 1e-4 * dist
                if score > best_score:
                    best_tid, best_score, best_dist = tid, score, dist
            if best_tid != -1:
                if _iou(
                    bb, self.tracks[best_tid]["bb"]
                ) >= self.iou_gate or best_dist <= (self.dist_gate**2):
                    matches.append((di, best_tid))
                    unmatched.remove(di)
        return matches, unmatched

    def update(self, dets_projectiles: List[Tuple[Tuple[int, int, int, int], float]]):
        self._predict_all()
        matches, unmatched = self._assign(dets_projectiles)

        for di, tid in matches:
            bb, conf = dets_projectiles[di]
            cx, cy = _cxcy(bb)
            self.tracks[tid]["kf"].update(cx, cy)
            self.tracks[tid]["bb"] = bb
            self.tracks[tid]["miss"] = 0

        for di in unmatched:
            bb, conf = dets_projectiles[di]
            cx, cy = _cxcy(bb)
            kf = Kalman2D(cx, cy)
            self.tracks[self.next_id] = {"kf": kf, "bb": bb, "age": 1, "miss": 0}
            self.next_id += 1

        for tid in [tid for tid, t in self.tracks.items() if t.get("miss", 0) > 0]:
            del self.tracks[tid]
        out = []
        for tid in sorted(self.tracks.keys()):
            t = self.tracks[tid]
            cx, cy, vx, vy = t["kf"].state()
            x, y, w, h = t["bb"]
            out.append(
                {
                    "id": tid,
                    "bb": (x, y, w, h),
                    "cx": cx,
                    "cy": cy,
                    "vx": vx,
                    "vy": vy,
                    "age": t["age"],
                }
            )
        return out
