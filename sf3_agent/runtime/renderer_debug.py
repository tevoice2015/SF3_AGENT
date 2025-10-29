# runtime/renderer_debug.py
import cv2
import numpy as np
from typing import Any

from sf3_agent.runtime.hud_utils import mask_union_hsv


def draw_rect(img, r, color, thick=2):
    x1, y1, x2, y2 = r
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)


class DebugRenderer:
    """
    Renderer de depuración para overlays:
      - ROIs (HP, meter, retratos)
      - BBoxes YOLO y asignación P1/P2
      - Texto de HUD (HP/drop, MTR/gain, SA)
      - Métricas de máscara del meter
      - Proyectiles (centro + id)
    """

    def __init__(self, hsv_meter_ranges: Any, thresh_meter_fraction: float):
        self.hsv_meter_ranges = hsv_meter_ranges
        self.thresh_meter_fraction = float(thresh_meter_fraction)

    def _mask_stats(self, roi_bgr):
        if roi_bgr is None or roi_bgr.size == 0:
            return 0, 0
        hsv = cv2.cvtColor(np.ascontiguousarray(roi_bgr), cv2.COLOR_BGR2HSV)
        m = mask_union_hsv(hsv, self.hsv_meter_ranges)
        cols = (m > 0).mean(axis=0) if m.size else np.zeros((1,), dtype=np.float32)
        full = int((cols >= self.thresh_meter_fraction).sum())
        onpx = int((m > 0).sum())
        return onpx, full

    def draw(
        self,
        vis,
        cfg,
        hp_p1,
        hp_p2,
        hp_drop_p1,
        hp_drop_p2,
        meter_p1,
        meter_p2,
        mtr_gain_p1,
        mtr_gain_p2,
        stock_ge1_p1,
        stock_ge1_p2,
        roi_m1,
        roi_m2,
        dets,
        p1bb,
        p2bb,
        projectiles,
        t_hud_ms=0.0,
        t_obs_ms=0.0,
        t_policy_ms=0.0,
        t_input_ms=0.0,
        t_telemetry_ms=0.0,
        t_detect_ms=0.0,
        t_track_ms=0.0,
        lock=0.0,
    ):
        # --- ROIs básicos
        draw_rect(vis, cfg.portrait_p1, (0, 200, 255), 1)
        draw_rect(vis, cfg.portrait_p2, (0, 200, 255), 1)
        draw_rect(vis, cfg.roi_hp_p1, (0, 255, 0), 1)
        draw_rect(vis, cfg.roi_hp_p2, (0, 255, 0), 1)
        draw_rect(vis, cfg.roi_meter_p1, (255, 200, 0), 1)
        draw_rect(vis, cfg.roi_meter_p2, (255, 200, 0), 1)
        draw_rect(vis, cfg.roi_meter_digit_p1, (200, 200, 0), 1)
        draw_rect(vis, cfg.roi_meter_digit_p2, (200, 200, 0), 1)

        # --- Métricas de máscara del meter
        on1, c1 = self._mask_stats(roi_m1)
        on2, c2 = self._mask_stats(roi_m2)

        # --- BBoxes YOLO (top-2) y asignación
        for bb, conf in dets[:2]:
            x, y, w1, h1 = bb
            cv2.rectangle(vis, (x, y), (x + w1, y + h1), (90, 220, 90), 1)
        if p1bb:
            x, y, w1, h1 = p1bb
            cv2.rectangle(vis, (x, y), (x + w1, y + h1), (255, 60, 60), 2)
            cv2.putText(
                vis,
                "P1",
                (x, max(10, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 60, 60),
                1,
                cv2.LINE_AA,
            )
        if p2bb:
            x, y, w2, h2 = p2bb
            cv2.rectangle(vis, (x, y), (x + w2, y + h2), (60, 200, 255), 2)
            cv2.putText(
                vis,
                "P2",
                (x, max(10, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (60, 200, 255),
                1,
                cv2.LINE_AA,
            )

        # --- Proyectiles (tracks)
        #   Espera 'projectiles' como lista de dicts: {id, bb=(x,y,w,h), cx, cy, vx, vy, age}
        #   Dibujamos: caja, centro, vector de velocidad y etiqueta con ID.
        if projectiles:
            for t in projectiles:
                try:
                    x, y, w, h = t.get("bb", (0, 0, 0, 0))
                    cx = float(t.get("cx", x + w / 2))
                    cy = float(t.get("cy", y + h / 2))
                    vx = float(t.get("vx", 0.0))
                    vy = float(t.get("vy", 0.0))
                    tid = int(t.get("id", 0))
                except Exception:
                    continue
                # Caja
                cv2.rectangle(
                    vis, (x, y), (x + w, y + h), (40, 220, 255), 1
                )  # naranja/cian suave
                # Centro
                cv2.circle(vis, (int(cx), int(cy)), 2, (0, 255, 255), -1)
                # Vector de velocidad (escalado para visibilidad)
                scale = 3.0
                tip_x = int(cx + vx * scale)
                tip_y = int(cy + vy * scale)
                cv2.arrowedLine(
                    vis,
                    (int(cx), int(cy)),
                    (tip_x, tip_y),
                    (0, 200, 255),
                    1,
                    tipLength=0.3,
                )
                # Etiqueta
                cv2.putText(
                    vis,
                    f"PRJ#{tid}",
                    (x, max(10, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 230, 230),
                    1,
                    cv2.LINE_AA,
                )

        # --- Textos HUD: HP/drop, MTR/gain, SA
        cv2.putText(
            vis,
            f"HP P1 {hp_p1:5.1f}%  drop {hp_drop_p1:4.1f}",
            (8, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (50, 255, 50),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"HP P2 {hp_p2:5.1f}%  drop {hp_drop_p2:4.1f}",
            (8, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (50, 255, 50),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"MTR P1 {meter_p1:5.1f}%  gain {mtr_gain_p1:4.1f}",
            (8, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 200, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            f"MTR P2 {meter_p2:5.1f}%  gain {mtr_gain_p2:4.1f}",
            (8, 94),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 200, 0),
            1,
            cv2.LINE_AA,
        )

        # SA (stock >= 1) labels
        txt_p1 = "SA1: ON" if stock_ge1_p1 else "SA1: OFF"
        txt_p2 = "SA1: ON" if stock_ge1_p2 else "SA1: OFF"
        col_on = (60, 200, 60)
        col_off = (50, 50, 220)
        x1, y1, x2, y2 = cfg.roi_meter_digit_p1
        cv2.putText(
            vis,
            txt_p1,
            (x2 + 7, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            col_on if stock_ge1_p1 else col_off,
            1,
            cv2.LINE_AA,
        )
        x1, y1, x2, y2 = cfg.roi_meter_digit_p2
        cv2.putText(
            vis,
            txt_p2,
            (x1 - 70, y2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            col_on if stock_ge1_p2 else col_off,
            1,
            cv2.LINE_AA,
        )

        # --- Pie de panel
        base_h = getattr(cfg, "base_h", vis.shape[0] if vis is not None else 0)
        base_y = max(0, int(base_h) - 30)
        info_color = (240, 240, 240)
        if getattr(cfg, "debug", False):
            dbg_lines = [
                f"YOLO {t_detect_ms:.2f}ms",
                f"Track {t_track_ms:.2f}ms",
                f"HUD {t_hud_ms:.2f}ms",
                f"Observation {t_obs_ms:.2f}ms",
                f"Policy {t_policy_ms:.2f}ms",
                f"Input {t_input_ms:.2f}ms",
                f"Telemetry/Debug {t_telemetry_ms:.2f}ms",
            ]
            line_spacing = 12
            for idx, text in enumerate(dbg_lines, start=1):
                y_pos = base_y - line_spacing * (len(dbg_lines) - idx + 1)
                y_pos = max(8, y_pos)
                cv2.putText(
                    vis,
                    text,
                    (8, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    info_color,
                    1,
                    cv2.LINE_AA,
                )
        total_ms = (
            float(t_detect_ms)
            + float(t_track_ms)
            + float(t_hud_ms)
            + float(t_obs_ms)
            + float(t_policy_ms)
            + float(t_input_ms)
            + float(t_telemetry_ms)
        )
        cv2.putText(
            vis,
            f"Total {total_ms:.2f}ms | cols_full L/R: {c1}/{c2} thr={self.thresh_meter_fraction:.2f}",
            (8, base_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            info_color,
            1,
            cv2.LINE_AA,
        )

        # Presentación
        cv2.imshow("SF3 Debug", vis)
