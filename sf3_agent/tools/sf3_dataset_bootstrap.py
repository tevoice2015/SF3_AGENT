# sf3_dataset_bootstrap.py
# ------------------------------------------------------------
# Bootstrap de dataset YOLO (clase única "fighter") desde la
# ventana de Fightcade/FBNeo (cliente 1x 384x224).
# - Captura por subcadena: "Street Fighter III 3rd Strike"
# - Recorta playfield (sin HUD)
# - Detecta 0..2 candidatos (jugadores) con bordes+CC
# - Guarda imágenes y etiquetas YOLO (formato .txt normalizado)
#
# Uso:
#   pip install mss opencv-python numpy pywin32
#   python sf3_dataset_bootstrap.py --frames 800 --stride 8 --out dataset_sf3 --split 0.9
#
# Luego corrige las etiquetas en tu herramienta preferida y entrena un YOLO tiny.
# ------------------------------------------------------------

import argparse
import ctypes
import ctypes.wintypes as W
import os
import time
from typing import Tuple, List
from collections import deque
import numpy as np
import cv2
import mss
import random
import shutil

# --------- Config fijo (1x) ----------
WINDOW_SUBSTR = "Street Fighter III 3rd Strike"
BASE_W, BASE_H = 384, 224
# Playfield (excluye HUD)
PF_ROI = (0, 26, BASE_W, BASE_H)  # x1,y1,x2,y2

# Detección rápida por bordes+CC (misma idea del runtime que te funcionaba)
EDGE_THR = 40
MEDIAN_STACK = 3
KERNEL3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
KERNEL_H5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))

# Filtros tamaño de candidatos (px a 1x)
MIN_AREA, MAX_AREA = 220, 6500
MIN_W, MAX_W = 12, 110
MIN_H, MAX_H = 40, 170
TOPK = 2  # guardamos a lo sumo dos

# --------- Win32 helpers ----------
user32 = ctypes.windll.user32
EnumWindowsProc = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)


def _get_window_text(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(512)
    user32.GetWindowTextW(hwnd, buf, 512)
    return buf.value


def _is_window_visible(hwnd: int) -> bool:
    return bool(user32.IsWindowVisible(hwnd))


def find_hwnd_by_substring(title_substr: str) -> int:
    target = {"hwnd": 0, "needle": title_substr.lower()}

    def enum_proc(hwnd, lparam):
        if not _is_window_visible(hwnd):
            return True
        title = _get_window_text(hwnd)
        if title and target["needle"] in title.lower():
            target["hwnd"] = hwnd
            return False
        return True

    cb = EnumWindowsProc(enum_proc)
    user32.EnumWindows(cb, 0)
    return int(target["hwnd"])


def get_client_rect_screen(hwnd: int) -> Tuple[int, int, int, int]:
    rect = W.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetClientRect failed")
    pt = W.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        raise RuntimeError("ClientToScreen failed")
    left, top = pt.x, pt.y
    right, bottom = left + rect.right, top + rect.bottom
    return (left, top, right, bottom)


# --------- Captura ----------
class WindowCapture:
    def __init__(self, title_substring: str):
        hwnd = find_hwnd_by_substring(title_substring)
        if not hwnd:
            raise Exception(f"No se encontró ventana con: '{title_substring}'")
        self.hwnd = hwnd
        self.sct = mss.mss()

    def grab_client(self):
        L, T, R, B = get_client_rect_screen(self.hwnd)
        w, h = R - L, B - T
        raw = self.sct.grab({"left": L, "top": T, "width": w, "height": h})
        img = np.array(raw)[:, :, :3].copy()  # BGRA->BGR contiguo
        return img, w, h


# --------- Utilidades ----------
def clip_bb(x, y, w, h, W_=BASE_W, H_=BASE_H):
    x = max(0, min(x, W_ - 1))
    y = max(0, min(y, H_ - 1))
    w = max(1, min(w, W_ - x))
    h = max(1, min(h, H_ - y))
    return x, y, w, h


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union


# --------- Detector débil (bordes + CC) ----------
class WeakDetector:
    def __init__(self):
        self.median_buf = deque(maxlen=MEDIAN_STACK)

    def detect_pf(self, pf_bgr) -> List[Tuple[int, int, int, int, float]]:
        gray = cv2.cvtColor(pf_bgr, cv2.COLOR_BGR2GRAY)
        self.median_buf.append(gray)
        if len(self.median_buf) >= MEDIAN_STACK:
            med = np.median(np.stack(list(self.median_buf), axis=0), axis=0).astype(
                np.uint8
            )
            base = cv2.absdiff(gray, med)
        else:
            base = gray
        gx = cv2.Sobel(base, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(base, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.addWeighted(
            cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0.0
        )
        _, edges = cv2.threshold(mag, EDGE_THR, 255, cv2.THRESH_BINARY)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, KERNEL3, iterations=1)
        edges = cv2.dilate(edges, KERNEL_H5, iterations=1)

        num, labels, stats_cc, _ = cv2.connectedComponentsWithStats(
            edges, 8, cv2.CV_32S
        )
        cands = []
        for i in range(1, num):
            x, y, w, h, area = stats_cc[i]
            if area < MIN_AREA or area > MAX_AREA:
                continue
            if w < MIN_W or w > MAX_W:
                continue
            if h < MIN_H or h > MAX_H:
                continue
            sub = mag[y : y + h, x : x + w]
            score = float(area) + 0.25 * float(sub.sum()) / max(1, (w * h))
            cands.append((x, y, w, h, score))
        # Mantén candidatos separados (evitar duplicar el mismo blob)
        cands.sort(key=lambda t: t[4], reverse=True)
        kept = []
        for c in cands:
            if all(iou(c[:4], k[:4]) < 0.3 for k in kept):
                kept.append(c)
            if len(kept) >= TOPK:
                break
        return kept


# --------- YOLO helpers ----------
def yolo_norm(x, y, w, h, W, H):
    # YOLO: cx/W, cy/H, w/W, h/H  (cx,cy centro)
    cx = (x + w / 2.0) / W
    cy = (y + h / 2.0) / H
    nw = w / W
    nh = h / H
    return cx, cy, nw, nh


def save_yolo_label(path_txt, boxes, W, H, cls=0):
    with open(path_txt, "w", encoding="utf-8") as f:
        for x, y, w, h in boxes:
            cx, cy, nw, nh = yolo_norm(x, y, w, h, W, H)
            # Clampear (por si acaso)
            cx = min(max(cx, 0.0), 1.0)
            cy = min(max(cy, 0.0), 1.0)
            nw = min(max(nw, 0.0), 1.0)
            nh = min(max(nh, 0.0), 1.0)
            f.write(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")


# --------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600, help="Cuántos frames muestrear")
    ap.add_argument("--stride", type=int, default=10, help="Tomar 1 de cada N frames")
    ap.add_argument(
        "--out", type=str, default="dataset_sf3", help="Carpeta salida dataset"
    )
    ap.add_argument(
        "--split", type=float, default=0.9, help="Fracción train (resto val)"
    )
    ap.add_argument(
        "--preview", action="store_true", help="Mostrar preview mientras genera"
    )
    args = ap.parse_args()

    # Estructura de carpetas YOLO
    out = args.out
    img_dir = os.path.join(out, "images")
    lbl_dir = os.path.join(out, "labels")
    for sub in ("train", "val"):
        os.makedirs(os.path.join(img_dir, sub), exist_ok=True)
        os.makedirs(os.path.join(lbl_dir, sub), exist_ok=True)

    wc = WindowCapture(WINDOW_SUBSTR)
    det = WeakDetector()

    print(f"[init] Capturando ventana: contiene '{WINDOW_SUBSTR}'")

    total = 0
    kept = 0
    t0 = time.time()

    # Para el split al final, guardamos temporalmente todo en 'tmp' y luego movemos
    tmp_img = os.path.join(out, "_tmp_images")
    os.makedirs(tmp_img, exist_ok=True)
    tmp_lbl = os.path.join(out, "_tmp_labels")
    os.makedirs(tmp_lbl, exist_ok=True)

    frame_idx = 0
    while kept < args.frames:
        frame, w, h = wc.grab_client()
        if (w, h) != (BASE_W, BASE_H):
            # Normaliza visualización si la ventana no está en 1x (aún así intentamos)
            frame = cv2.resize(frame, (BASE_W, BASE_H), interpolation=cv2.INTER_NEAREST)

        # stride: solo guardamos 1 de cada N
        if frame_idx % args.stride != 0:
            frame_idx += 1
            continue

        x1, y1, x2, y2 = PF_ROI
        pf = frame[y1:y2, x1:x2].copy()
        cands = det.detect_pf(pf)  # coords relativas a pf

        boxes = []
        for x, y, wc_, hc_, _ in cands:
            # ya están en coords PF (0..Wpf, 0..Hpf)
            boxes.append((x, y, wc_, hc_))

        # Guardamos incluso si hay 0..2 (corregirás luego)
        fname = f"sf3_{int(time.time()*1000)}_{frame_idx:06d}"
        img_path = os.path.join(tmp_img, fname + ".png")
        lbl_path = os.path.join(tmp_lbl, fname + ".txt")

        cv2.imwrite(img_path, pf)
        save_yolo_label(lbl_path, boxes, W=pf.shape[1], H=pf.shape[0], cls=0)

        if args.preview:
            vis = pf.copy()
            for x, y, wc_, hc_ in boxes:
                cv2.rectangle(vis, (x, y), (x + wc_, y + hc_), (0, 255, 0), 1)
            cv2.imshow("preview", vis)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break

        kept += 1
        total += 1
        frame_idx += 1

        if kept % 50 == 0:
            dt = time.time() - t0
            print(f"[prog] guardados={kept}/{args.frames}  ~{kept/dt:.1f} fps")

    if args.preview:
        cv2.destroyAllWindows()

    # Split train/val
    all_imgs = [f for f in os.listdir(tmp_img) if f.lower().endswith(".png")]
    random.shuffle(all_imgs)
    n_train = int(len(all_imgs) * args.split)

    for i, imgf in enumerate(all_imgs):
        stem = os.path.splitext(imgf)[0]
        lblf = stem + ".txt"
        src_img = os.path.join(tmp_img, imgf)
        src_lbl = os.path.join(tmp_lbl, lblf)
        subset = "train" if i < n_train else "val"
        dst_img = os.path.join(img_dir, subset, imgf)
        dst_lbl = os.path.join(lbl_dir, subset, lblf)
        shutil.move(src_img, dst_img)
        shutil.move(src_lbl, dst_lbl)

    # Limpia temporales
    shutil.rmtree(tmp_img, ignore_errors=True)
    shutil.rmtree(tmp_lbl, ignore_errors=True)

    print(
        f"[done] Imágenes: {len(all_imgs)}  split: train={n_train}, val={len(all_imgs)-n_train}"
    )
    print(f"[info] Dataset en: {os.path.abspath(out)}")
    print(
        "      Estructura YOLO:\n"
        "        out/images/train/*.png\n"
        "        out/images/val/*.png\n"
        "        out/labels/train/*.txt\n"
        "        out/labels/val/*.txt"
    )


if __name__ == "__main__":
    main()
