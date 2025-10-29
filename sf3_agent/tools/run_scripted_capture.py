"""
Scripted capture runner

Orquesta dos jugadores con keymaps separados en un solo proceso, reproduce
un guion determinista por personaje y captura frames + anotaciones opcionales.

Anotaciones compatibles con AnnotationDataset (sf3_agent.testing.evaluation):
  {
    "frame_index": int,
    "image": "relative/path.png",
    "P1character": "ken",
    "P2character": "ryu",
    "fighters": [
        {"identity": "P1", "bbox": [x,y,w,h]},
        {"identity": "P2", "bbox": [x,y,w,h]},
    ],
    "projectiles": []
  }

Uso basico:
  python -m sf3_agent.tools.run_scripted_capture \
     --out captures --characters ryu,ken --budget 200 --annotate none

Con tracking (requiere modelo YOLO):
  python -m sf3_agent.tools.run_scripted_capture \
     --out captures --characters ryu --annotate track --yolo-model yolov8n.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2

from sf3_agent.runtime.input_io import InputIO, FrameClock
from sf3_agent.runtime.input_backend import build_input_backend, MockInputBackend
from sf3_agent.runtime.rate_limiter import CommandRateLimiter
from sf3_agent.runtime.settings.loader import load_settings
from sf3_agent.runtime.di import build_input
from sf3_agent.testing.scripted_scenario import ScriptedScenarioBuilder
from sf3_agent.policy.actions import (
    resolve_action_sequence,
    KEYS_P1,
    KEYS_P2,
)
from sf3_agent.tools.sf3_dataset_bootstrap import WindowCapture, PF_ROI, BASE_W, BASE_H


def _norm_char(name: str) -> str:
    return name.replace(" ", "").replace("-", "").lower()


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _group_timeline_by_frame(timeline) -> Dict[int, List]:
    by_f: Dict[int, List] = {}
    for evt in timeline:
        by_f.setdefault(int(evt.frame), []).append(evt)
    return by_f


def _capture_frame(capture: WindowCapture, roi) -> cv2.Mat:
    frame_bgr, w, h = capture.grab_client()
    if (w, h) != (BASE_W, BASE_H):
        frame_bgr = cv2.resize(
            frame_bgr, (BASE_W, BASE_H), interpolation=cv2.INTER_NEAREST
        )
    x1, y1, x2, y2 = roi
    return frame_bgr[y1:y2, x1:x2].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True, help="Directorio de salida")
    ap.add_argument(
        "--characters",
        type=str,
        default="ryu",
        help=(
            'Lista separada por coma o "all" para rotacion basica. '
            "Para pares personalizados usa P1:P2 (p.ej. ken:chun)."
        ),
    )
    ap.add_argument(
        "--p2-character",
        type=str,
        default="ryu",
        help=(
            "Oponente por defecto (P2) cuando no se especifica en --characters. "
            "Se normaliza quitando espacios y guiones."
        ),
    )
    ap.add_argument("--budget", type=int, default=200, help="Frames por personaje")
    ap.add_argument(
        "--window-substr",
        type=str,
        default="Street Fighter III 3rd Strike",
        help="Substring del título de ventana",
    )
    ap.add_argument("--fps", type=float, default=59.94, help="FPS del frame clock")
    ap.add_argument(
        "--annotate",
        choices=["none", "detect", "track"],
        default="none",
        help="Modo de anotación (recomendado: track)",
    )
    ap.add_argument(
        "--roi",
        type=str,
        default="full",
        help='ROI de captura: "full", "pf" (playfield) o "x1,y1,x2,y2"',
    )
    ap.add_argument(
        "--yolo-model", type=str, default=None, help="Ruta al modelo YOLO .pt"
    )
    ap.add_argument(
        "--yolo-conf", type=float, default=0.25, help="Confianza mínima YOLO"
    )
    ap.add_argument(
        "--device", type=str, default=None, help="Dispositivo YOLO (cpu/cuda:0)"
    )
    ap.add_argument(
        "--preview", action="store_true", help="Mostrar preview mientras captura"
    )
    ap.add_argument(
        "--capture-stride",
        type=int,
        default=4,
        help="Guardar 1 de cada N frames (por defecto 4 => ~1/4)",
    )
    args = ap.parse_args()

    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    ann_file = out_dir / "annotations.jsonl"
    _ensure_dir(img_dir)
    ann_fh = ann_file.open("a", encoding="utf-8")

    cfg = load_settings()
    input_component = build_input(cfg)
    backend_kind = input_component.get("backend", "win32")
    default_keywords = input_component.get("window_keywords") or []
    wnd_keywords = [args.window_substr] if args.window_substr else default_keywords
    rate_limit = int(input_component.get("rate_limit") or 0)

    def _make_controller():
        backend = None
        try:
            backend = build_input_backend(
                kind=backend_kind, window_keywords=wnd_keywords
            )
        except ImportError:
            backend = input_component.get("backend_instance")
            if backend is None and backend_kind.lower() != "mock":
                backend = MockInputBackend()
        except Exception:
            backend = input_component.get("backend_instance")
        limiter = CommandRateLimiter(rate_limit) if rate_limit > 0 else None
        return InputIO(
            window_keywords=wnd_keywords,
            backend=backend,
            backend_kind=backend_kind,
            rate_limiter=limiter,
            rate_limit_cmds_per_sec=None if limiter else rate_limit,
        )

    # Controladores por jugador con keymaps separados
    p1 = _make_controller()
    p2 = _make_controller()
    for io in (p1, p2):
        io.focus_window()

    clock = FrameClock(args.fps)
    capture = WindowCapture(args.window_substr)

    # Resolver ROI
    roi = (0, 0, BASE_W, BASE_H)
    roi_arg = (args.roi or "").strip().lower()
    if roi_arg == "pf":
        roi = PF_ROI
    elif roi_arg == "full" or roi_arg == "":
        roi = (0, 0, BASE_W, BASE_H)
    else:
        try:
            parts = [int(p) for p in roi_arg.split(",")]
            if len(parts) == 4:
                x1, y1, x2, y2 = parts
                x1 = max(0, min(x1, BASE_W - 1))
                y1 = max(0, min(y1, BASE_H - 1))
                x2 = max(x1 + 1, min(x2, BASE_W))
                y2 = max(y1 + 1, min(y2, BASE_H))
                roi = (x1, y1, x2, y2)
        except Exception:
            roi = (0, 0, BASE_W, BASE_H)

    # Anotación opcional con YOLO + IdentityTrackerAdapter
    detector = None
    tracker_adapter = None
    if args.annotate in ("detect", "track"):
        if not args.yolo_model:
            raise SystemExit("--yolo-model es requerido para annotate=detect/track")
        from sf3_agent.runtime.vision_provider import YOLODetector
        from sf3_agent.testing.detection_tracking_evaluation import (
            YOLODetectorAdapter,
            IdentityTrackerAdapter,
        )
        from sf3_agent.runtime.main_loop import LoopConfig

        detector = YOLODetector(
            args.yolo_model, conf=args.yolo_conf, device=args.device
        )
        detector = YOLODetectorAdapter(detector)
        tracker_adapter = (
            IdentityTrackerAdapter(loop_config=LoopConfig())
            if args.annotate == "track"
            else None
        )

    default_p2 = _norm_char(args.p2_character)
    char_tokens = (
        [
            "alex",
            "akuma",
            "chun",
            "dudley",
            "elena",
            "gill",
            "gouki",
            "hugo",
            "ibuki",
            "ken",
            "makoto",
            "necro",
            "oro",
            "q",
            "remy",
            "ryu",
            "sean",
            "twelve",
            "urien",
            "yang",
            "yun",
        ]
        if args.characters.strip().lower() == "all"
        else [s.strip() for s in args.characters.split(",") if s.strip()]
    )

    def _split_pair(token: str) -> tuple[str, str]:
        cleaned = token.strip()
        for sep in (":", "/", "|", ";"):
            if sep in cleaned:
                left, right = cleaned.split(sep, 1)
                left = left.strip()
                right = right.strip()
                if not left:
                    left = cleaned
                if not right:
                    right = default_p2
                return _norm_char(left), _norm_char(right)
        return _norm_char(cleaned), default_p2

    char_pairs = [_split_pair(tok) for tok in char_tokens]

    builder = ScriptedScenarioBuilder(frame_budget=args.budget)

    try:
        for p1_name, p2_name in char_pairs:
            script = builder.build_for_character(p1_name)
            by_frame = _group_timeline_by_frame(script.timeline())
            for frame_idx in range(args.budget):
                # Despacha acciones programadas en este frame (P1 y P2)
                for evt in by_frame.get(frame_idx, []):
                    keys = KEYS_P1 if evt.player.upper() == "P1" else KEYS_P2
                    facing_right = True if evt.player.upper() == "P1" else False
                    try:
                        seq = resolve_action_sequence(
                            evt.action, facing_right, keys=keys
                        )
                        (p1 if evt.player.upper() == "P1" else p2).play_action(seq)
                    except KeyError:
                        # acción no reconocida; la omitimos
                        pass

                # Captura frame (playfield recortado)
                pf = _capture_frame(capture, roi)

                # Si hay anotación, computar detecciones/track en TODOS los frames
                dets = None
                pred = None
                if args.annotate in ("detect", "track") and detector is not None:
                    dets = detector.detect(pf)
                    if args.annotate == "track" and tracker_adapter is not None:
                        pred = tracker_adapter.update(pf, dets, frame_idx)

                # Estride de captura: guardar solo 1 de cada N frames
                if args.capture_stride > 1 and (
                    frame_idx % max(1, int(args.capture_stride)) != 0
                ):
                    # opcionalmente seguir mostrando preview
                    if args.preview:
                        vis = pf.copy()
                        cv2.imshow("scripted_capture", vis)
                        if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                            raise KeyboardInterrupt
                    continue

                # Nombre de salida y ruta relativa para AnnotationDataset
                out_rel = Path("images") / f"{p1_name}_{p2_name}_{frame_idx:06d}.png"
                out_abs = out_dir / out_rel
                _ensure_dir(out_abs.parent)
                cv2.imwrite(str(out_abs), pf)

                fighters = []
                projectiles = []
                if (
                    args.annotate in ("detect", "track")
                    and detector is not None
                    and dets is not None
                ):
                    if args.annotate == "detect":
                        # Guardamos proyectiles si están presentes
                        for d in dets:
                            if str(d.label).lower() == "projectile":
                                x, y, w, h = [int(v) for v in d.bbox]
                                projectiles.append(
                                    {"bbox": [x, y, w, h], "cls": "projectile"}
                                )
                    else:
                        # Tracking con identidad
                        if pred is not None:
                            if pred.bbox_p1 is not None:
                                x, y, w, h = [int(v) for v in pred.bbox_p1]
                                fighters.append(
                                    {"identity": "P1", "bbox": [x, y, w, h]}
                                )
                            if pred.bbox_p2 is not None:
                                x, y, w, h = [int(v) for v in pred.bbox_p2]
                                fighters.append(
                                    {"identity": "P2", "bbox": [x, y, w, h]}
                                )
                        # Además, proyectiles detectados
                        for d in dets:
                            if str(d.label).lower() == "projectile":
                                x, y, w, h = [int(v) for v in d.bbox]
                                projectiles.append(
                                    {"bbox": [x, y, w, h], "cls": "projectile"}
                                )

                rec = {
                    "frame_index": frame_idx,
                    "image": str(out_rel).replace("\\", "/"),
                    "P1character": p1_name,
                    "P2character": p2_name,
                    "fighters": fighters,
                    "projectiles": projectiles,
                }
                ann_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if args.preview:
                    vis = pf.copy()
                    for f in fighters:
                        x, y, w, h = f.get("bbox", [0, 0, 0, 0])
                        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
                    cv2.imshow("scripted_capture", vis)
                    if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        raise KeyboardInterrupt

                # Avanza exactamente 1 frame hacia el siguiente índice
                clock.wait(1)

        if args.preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    finally:
        ann_fh.close()

    print(f"[done] Capturas en: {out_dir}")


if __name__ == "__main__":
    main()
