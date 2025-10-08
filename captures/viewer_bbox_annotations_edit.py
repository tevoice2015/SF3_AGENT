# viewer_bbox_annotations_edit.py
# Uso:
#   python viewer_bbox_annotations_edit.py --ann annotations.jsonl
#   [--scale 2.0] [--sort frame_index] [--start 0] [--hud] [--no-labels]
#
# Controles:
#   Navegar: A / D | Home / End
#   Selección: clic sobre caja | 1=P1 | 2=P2
#   Mover: arrastrar dentro | Flechas (±1) | Shift+Flechas (±10)
#   Redimensionar (mouse): esquinas o bordes
#   Redimensionar (teclado): Ctrl+Flechas (±1) | Ctrl+Shift+Flechas (±10)
#   Crear projectile: N (en el cursor)
#   Borrar seleccionado (P1/P2 o Proj): Supr/Del (o X)
#   Crear/seleccionar P1: Shift+1 (P)
#   Crear/seleccionar P2: Shift+2 (O)
#   Switch identidades P1↔P2 (frame actual): T
#   Bloqueo de aspecto: L (ON/OFF)
#   Guardar: S (frame) | Ctrl+S (todo)
#   Mostrar ayuda en CLI: H
#   Salir: Q / ESC
#
import argparse
import json
import os
import shutil
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

# --- Colores (BGR) ---
GREEN = (0, 255, 0)  # P1
BLUE = (255, 128, 0)  # P2
RED = (0, 0, 255)  # Proj
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 255, 255)

HANDLE_SIZE = 6  # px (coords de imagen) para detectar esquina
EDGE_TOL = 6  # px (coords de imagen) para detectar borde

# Códigos extendidos (cv2.waitKeyEx)
VK_LEFT = 2424832
VK_UP = 2490368
VK_RIGHT = 2555904
VK_DOWN = 2621440
VK_HOME = 2359296
VK_END = 2293760

# Variantes comunes de tecla Delete en waitKeyEx (Windows/Linux/Mac)
DELETE_KEYS = {
    46,
    3014656,
    65535,
    255,
    127,
}  # 46='Delete', 3014656=VK_DELETE, 255/127 en algunos layouts


def is_delete_key(k: int) -> bool:
    return k in DELETE_KEYS


def load_annotations(
    jsonl_path: str, sort_key: Optional[str] = "frame_index"
) -> List[Dict[str, Any]]:
    entries = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                entries.append(obj)
            except json.JSONDecodeError:
                pass
    if sort_key and all(sort_key in e for e in entries):
        entries.sort(key=lambda e: e[sort_key])
    return entries


def resolve_image_path(base_dir: str, img_path: str) -> str:
    return (
        img_path
        if os.path.isabs(img_path)
        else os.path.normpath(os.path.join(base_dir, img_path))
    )


def clamp_bbox(bbox, w_img, h_img):
    x, y, w, h = bbox
    x = max(0, min(int(x), w_img - 1))
    y = max(0, min(int(y), h_img - 1))
    w = max(1, min(int(w), w_img - x))
    h = max(1, min(int(h), h_img - y))
    return [x, y, w, h]


def draw_bbox(
    img: np.ndarray,
    bbox: List[int],
    color: Tuple[int, int, int],
    label: str,
    selected: bool,
    show_label: bool,
):
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    thickness = 2 if not selected else 3
    cv2.rectangle(img, (x, y), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

    if show_label:
        text = label
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        th = th + baseline
        box_y = max(0, y - th - 2)
        cv2.rectangle(img, (x, box_y), (x + tw + 6, box_y + th + 4), color, -1)
        cv2.putText(
            img,
            text,
            (x + 3, box_y + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    if selected:
        hs = max(4, HANDLE_SIZE)
        for cx, cy in [(x, y), (x2, y), (x, y2), (x2, y2)]:
            cv2.rectangle(img, (cx - hs, cy - hs), (cx + hs, cy + hs), YELLOW, -1)


def draw_overlay(img: np.ndarray, lines: List[str]):
    x, y = 6, 16
    for i, line in enumerate(lines):
        cv2.putText(
            img,
            line,
            (x + 1, y + 1 + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            BLACK,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            line,
            (x, y + i * 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            WHITE,
            1,
            cv2.LINE_AA,
        )


def normalize_projectiles(projs):
    out = []
    if not isinstance(projs, list):
        return out
    for p in projs:
        if (
            isinstance(p, dict)
            and isinstance(p.get("bbox"), list)
            and len(p["bbox"]) == 4
        ):
            out.append(
                {
                    "bbox": [int(v) for v in p["bbox"]],
                    **{k: v for k, v in p.items() if k != "bbox"},
                }
            )
        elif isinstance(p, (list, tuple)) and len(p) == 4:
            out.append({"bbox": [int(v) for v in p], "identity": "Proj"})
    return out


def print_controls():
    msg = """
[Controles]
  Navegar: A / D | Home / End
  Selección: clic en caja | 1=P1 | 2=P2
  Mover: arrastrar dentro | Flechas (±1) | Shift+Flechas (±10)
  Redimensionar (mouse): esquinas o bordes
  Redimensionar (teclado): Ctrl+Flechas (±1) | Ctrl+Shift+Flechas (±10)
  Crear projectile: N (en cursor)
  Borrar seleccionado (P1/P2 o Proj): Supr/Del (o X)
  Crear/seleccionar P1: Shift+1 (P)
  Crear/seleccionar P2: Shift+2 (O)
  Switch identidades P1↔P2 (frame actual): T
  Bloqueo de aspecto: L (ON/OFF)
  Guardar: S (frame) | Ctrl+S (todo)
  Mostrar esta ayuda: H
  Salir: Q / ESC
"""
    print(msg.strip(), flush=True)


def print_status(idx, total, entry, modified, lock_aspect, sel_kind):
    print(
        f"[{idx+1}/{total}] frame_index={entry.get('frame_index', '?')} img={os.path.basename(entry.get('image', ''))} "
        f"modificado={'sí' if modified else 'no'} aspect_lock={'ON' if lock_aspect else 'OFF'} sel={sel_kind}",
        flush=True,
    )


class Editor:
    def __init__(self, entries, base_dir, scale, show_hud: bool, show_labels: bool):
        self.entries = entries
        self.base_dir = base_dir
        self.scale = scale
        self.idx = 0
        self.win = "BBox Editor"
        self.backup_made = False
        self.ann_path = None
        self.modified = set()
        self.lock_aspect = False
        self.show_hud = show_hud
        self.show_labels = show_labels

        # estado de selección
        self.sel_kind = None  # "P1", "P2", ("PROJ", i)
        self.drag_mode = (
            None  # "move", "resize_tl/tr/bl/br", "resize_edge_left/right/top/bottom"
        )
        self.drag_start = None
        self.orig_bbox = None
        self.orig_aspect = None
        self.cursor_img_xy = (0, 0)

        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win, self.on_mouse)

    def entry(self):
        return self.entries[self.idx]

    def _get_image(self, entry):
        p = resolve_image_path(self.base_dir, entry.get("image", ""))
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            img = np.full((224, 384, 3), 30, np.uint8)
            if self.show_hud:
                draw_overlay(img, ["Imagen no encontrada:", p])
        return img

    def _fighters(self, entry):
        f = entry.get("fighters", [])
        p1 = next((x for x in f if str(x.get("identity", "")).upper() == "P1"), None)
        p2 = next((x for x in f if str(x.get("identity", "")).upper() == "P2"), None)
        return p1, p2

    def _ensure_fighter(self, identity: str, cx: int, cy: int, img_w: int, img_h: int):
        e = self.entry()
        fighters = list(e.get("fighters", []))
        ident_up = identity.upper()
        found = None
        for f in fighters:
            if str(f.get("identity", "")).upper() == ident_up:
                found = f
                break
        if found is None:
            w = max(16, img_w // 16)
            h = max(28, img_h // 8)
            nb = clamp_bbox([cx - w // 2, cy - h // 2, w, h], img_w, img_h)
            fighters.append({"identity": ident_up, "bbox": nb})
            e["fighters"] = fighters
            self.modified.add(self.idx)
            self.sel_kind = ident_up
        else:
            self.sel_kind = ident_up

    def _remove_selected_fighter(self):
        if self.sel_kind not in ("P1", "P2"):
            return
        e = self.entry()
        fighters = list(e.get("fighters", []))
        new_f = [
            f for f in fighters if str(f.get("identity", "")).upper() != self.sel_kind
        ]
        if len(new_f) != len(fighters):
            e["fighters"] = new_f
            self.modified.add(self.idx)
            self.sel_kind = None

    def _projectiles(self, entry):
        return normalize_projectiles(entry.get("projectiles", []))

    def _set_projectiles(self, entry, projs_norm):
        entry["projectiles"] = projs_norm

    def _hit_test(self, pt, bbox):
        x, y = pt
        bx, by, bw, bh = bbox
        x2, y2 = bx + bw, by + bh

        # Esquinas
        hs = HANDLE_SIZE
        corners = {"tl": (bx, by), "tr": (x2, by), "bl": (bx, y2), "br": (x2, y2)}
        for name, (cx, cy) in corners.items():
            if (abs(x - cx) <= hs) and (abs(y - cy) <= hs):
                return ("handle", name)

        # Bordes
        et = EDGE_TOL
        on_left = abs(x - bx) <= et and (by - et) <= y <= (y2 + et)
        on_right = abs(x - x2) <= et and (by - et) <= y <= (y2 + et)
        on_top = abs(y - by) <= et and (bx - et) <= x <= (x2 + et)
        on_bottom = abs(y - y2) <= et and (bx - et) <= x <= (x2 + et)
        if on_left:
            return ("edge", "left")
        if on_right:
            return ("edge", "right")
        if on_top:
            return ("edge", "top")
        if on_bottom:
            return ("edge", "bottom")

        if (bx <= x <= x2) and (by <= y <= y2):
            return ("move", None)
        return (None, None)

    def _pick(self, x, y):
        e = self.entry()
        p1, p2 = self._fighters(e)
        projs = self._projectiles(e)

        for i in reversed(range(len(projs[:]))):
            bbox = projs[i]["bbox"]
            hit, hname = self._hit_test((x, y), bbox)
            if hit:
                return ("PROJ", i, hit, hname)

        if p2 and p2.get("bbox"):
            hit, hname = self._hit_test((x, y), p2["bbox"])
            if hit:
                return ("P2", None, hit, hname)
        if p1 and p1.get("bbox"):
            hit, hname = self._hit_test((x, y), p1["bbox"])
            if hit:
                return ("P1", None, hit, hname)
        return (None, None, None, None)

    def on_mouse(self, event, mx, my, flags, userdata):
        def to_img_coords(mx, my, img_w, img_h):
            x = int(mx / self.scale)
            y = int(my / self.scale)
            return max(0, min(x, img_w - 1)), max(0, min(y, img_h - 1))

        img = self._get_image(self.entry())
        ih, iw = img.shape[:2]
        x, y = to_img_coords(mx, my, iw, ih)
        self.cursor_img_xy = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            kind, idx, hit, hname = self._pick(x, y)
            self.sel_kind = (
                kind
                if kind in ("P1", "P2")
                else ("PROJ", idx) if kind == "PROJ" else None
            )
            if self.sel_kind:
                bbox = self._get_selected_bbox()
                self.orig_bbox = bbox.copy() if bbox else None
                self.orig_aspect = (bbox[2] / max(1, bbox[3])) if bbox else None
                if hit == "move":
                    self.drag_mode = "move"
                elif hit == "handle":
                    self.drag_mode = f"resize_{hname}"
                elif hit == "edge":
                    self.drag_mode = f"resize_edge_{hname}"
                self.drag_start = (x, y) if self.drag_mode else None
            else:
                self.drag_mode = None
                self.drag_start = None
                self.orig_bbox = None
                self.orig_aspect = None

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag_mode and self.orig_bbox is not None:
                dx = x - self.drag_start[0]
                dy = y - self.drag_start[1]
                bx, by, bw, bh = self.orig_bbox

                if self.drag_mode == "move":
                    nb = [bx + dx, by + dy, bw, bh]
                else:
                    x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                    if self.drag_mode.endswith("tl"):
                        x1 += dx
                        y1 += dy
                    elif self.drag_mode.endswith("tr"):
                        x2 += dx
                        y1 += dy
                    elif self.drag_mode.endswith("bl"):
                        x1 += dx
                        y2 += dy
                    elif self.drag_mode.endswith("br"):
                        x2 += dx
                        y2 += dy
                    elif self.drag_mode.endswith("edge_left"):
                        x1 += dx
                    elif self.drag_mode.endswith("edge_right"):
                        x2 += dx
                    elif self.drag_mode.endswith("edge_top"):
                        y1 += dy
                    elif self.drag_mode.endswith("edge_bottom"):
                        y2 += dy

                    if self.lock_aspect and self.orig_aspect is not None:
                        nx1, ny1, nx2, ny2 = (
                            min(x1, x2),
                            min(y1, y2),
                            max(x1, x2),
                            max(y1, y2),
                        )
                        nw, nh = nx2 - nx1, ny2 - ny1
                        if nh <= 0:
                            nh = 1
                        cur_aspect = nw / nh
                        target = self.orig_aspect
                        if cur_aspect > target:
                            nw = int(round(nh * target))
                            if self.drag_mode.endswith(("tl", "bl", "edge_left")):
                                nx1 = nx2 - nw
                            else:
                                nx2 = nx1 + nw
                        else:
                            nh = int(round(nw / target)) if target != 0 else nh
                            if self.drag_mode.endswith(("tl", "tr", "edge_top")):
                                ny1 = ny2 - nh
                            else:
                                ny2 = ny1 + nh
                        nb = [nx1, ny1, nx2 - nx1, ny2 - ny1]
                    else:
                        nb = [min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)]

                nb = clamp_bbox(nb, iw, ih)
                self._set_selected_bbox(nb)
                self.modified.add(self.idx)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drag_mode = None
            self.drag_start = None
            self.orig_bbox = None
            self.orig_aspect = None

    def _get_selected_bbox(self) -> Optional[List[int]]:
        e = self.entry()
        if self.sel_kind == "P1":
            p1, _ = self._fighters(e)
            return p1.get("bbox") if p1 else None
        if self.sel_kind == "P2":
            _, p2 = self._fighters(e)
            return p2.get("bbox") if p2 else None
        if isinstance(self.sel_kind, tuple) and self.sel_kind[0] == "PROJ":
            i = self.sel_kind[1]
            projs = self._projectiles(e)
            if 0 <= i < len(projs):
                return projs[i]["bbox"]
        return None

    def _set_selected_bbox(self, bbox: List[int]):
        e = self.entry()
        if self.sel_kind == "P1":
            p1, _ = self._fighters(e)
            if p1:
                p1["bbox"] = [int(v) for v in bbox]
        elif self.sel_kind == "P2":
            _, p2 = self._fighters(e)
            if p2:
                p2["bbox"] = [int(v) for v in bbox]
        elif isinstance(self.sel_kind, tuple) and self.sel_kind[0] == "PROJ":
            i = self.sel_kind[1]
            projs = self._projectiles(e)
            if 0 <= i < len(projs):
                projs[i]["bbox"] = [int(v) for v in bbox]
                self._set_projectiles(e, projs)

    def _ensure_backup(self):
        if self.ann_path and not self.backup_made:
            bak = self.ann_path + ".bak"
            if not os.path.exists(bak):
                shutil.copyfile(self.ann_path, bak)
            self.backup_made = True

    def save_all(self):
        self._ensure_backup()
        with open(self.ann_path, "w", encoding="utf-8") as f:
            for e in self.entries:
                e2 = dict(e)
                e2["projectiles"] = normalize_projectiles(e2.get("projectiles", []))
                if "fighters" in e2 and isinstance(e2["fighters"], list):
                    for ff in e2["fighters"]:
                        if isinstance(ff.get("bbox"), list) and len(ff["bbox"]) == 4:
                            ff["bbox"] = [int(v) for v in ff["bbox"]]
                f.write(json.dumps(e2, ensure_ascii=False) + "\n")

    def save_one(self, index: int):
        self.save_all()

    def render(self):
        e = self.entry()
        img = self._get_image(e)
        ih, iw = img.shape[:2]

        p1, p2 = self._fighters(e)
        projs = self._projectiles(e)

        if p1 and p1.get("bbox"):
            selected = self.sel_kind == "P1"
            draw_bbox(img, p1["bbox"], GREEN, "P1", selected, self.show_labels)
        if p2 and p2.get("bbox"):
            selected = self.sel_kind == "P2"
            draw_bbox(img, p2["bbox"], BLUE, "P2", selected, self.show_labels)
        for i, p in enumerate(projs):
            selected = (
                isinstance(self.sel_kind, tuple)
                and self.sel_kind[0] == "PROJ"
                and self.sel_kind[1] == i
            )
            label = f"Proj{i}"
            draw_bbox(img, p["bbox"], RED, label, selected, self.show_labels)

        if self.show_hud:
            aspect = "ON" if self.lock_aspect else "OFF"
            lines = [
                (
                    f"idx {self.idx+1}/{len(self.entries)}  "
                    f"frame: {e.get('frame_index', '?')}  "
                    f"img: {os.path.basename(e.get('image', ''))}"
                ),
                (
                    f"Aspect(L): {aspect}  "
                    f"Modificado: {'sí' if self.idx in self.modified else 'no'}  "
                    f"Sel: {self.sel_kind}"
                ),
                "S/Ctrl+S guardar | H ayuda en CLI | Q/ESC salir",
            ]
            draw_overlay(img, lines)

        if self.scale and self.scale != 1.0:
            img = cv2.resize(
                img,
                (int(iw * self.scale), int(ih * self.scale)),
                interpolation=cv2.INTER_NEAREST,
            )
        return img

    def add_projectile_at_cursor(self):
        e = self.entry()
        projs = self._projectiles(e)
        cx, cy = self.cursor_img_xy
        nb = [cx - 8, cy - 8, 16, 16]
        img = self._get_image(e)
        ih, iw = img.shape[:2]
        nb = clamp_bbox(nb, iw, ih)
        projs.append({"bbox": nb, "identity": "Proj"})
        self._set_projectiles(e, projs)
        self.sel_kind = ("PROJ", len(projs) - 1)
        self.modified.add(self.idx)
        print("[add] projectile @", nb, flush=True)

    def delete_selected_projectile(self):
        if not (isinstance(self.sel_kind, tuple) and self.sel_kind[0] == "PROJ"):
            return
        i = self.sel_kind[1]
        e = self.entry()
        projs = self._projectiles(e)
        if 0 <= i < len(projs):
            removed = projs.pop(i)
            self._set_projectiles(e, projs)
            self.sel_kind = None
            self.modified.add(self.idx)
            print(f"[del] projectile removed {removed}", flush=True)

    def nudge_selected(self, dx, dy):
        bbox = self._get_selected_bbox()
        if bbox is None:
            return
        img = self._get_image(self.entry())
        ih, iw = img.shape[:2]
        nb = [bbox[0] + dx, bbox[1] + dy, bbox[2], bbox[3]]
        nb = clamp_bbox(nb, iw, ih)
        self._set_selected_bbox(nb)
        self.modified.add(self.idx)
        print(f"[nudge] {self.sel_kind} -> {nb}", flush=True)

    def create_or_select_p1p2(self, identity: str):
        img = self._get_image(self.entry())
        ih, iw = img.shape[:2]
        cx, cy = self.cursor_img_xy
        self._ensure_fighter(identity, cx, cy, iw, ih)
        print(f"[ensure] {identity} ready at cursor {self.cursor_img_xy}", flush=True)

    # -------- Switch identidades P1<->P2 (solo frame actual) ----------
    def _swap_p1p2_in_entry(self, e) -> bool:
        """Devuelve True si aplicó algún cambio."""
        fighters = list(e.get("fighters", []))
        p1 = None
        p2 = None
        p1_idx = -1
        p2_idx = -1
        for i, f in enumerate(fighters):
            ident = str(f.get("identity", "")).upper()
            if ident == "P1":
                p1, p1_idx = f, i
            elif ident == "P2":
                p2, p2_idx = f, i

        if p1 and p2:
            fighters[p1_idx]["identity"], fighters[p2_idx]["identity"] = "P2", "P1"
            e["fighters"] = fighters
            return True
        elif p1 and not p2:
            fighters[p1_idx]["identity"] = "P2"
            e["fighters"] = fighters
            return True
        elif p2 and not p1:
            fighters[p2_idx]["identity"] = "P1"
            e["fighters"] = fighters
            return True
        return False

    def swap_current(self) -> int:
        e = self.entry()
        changed = self._swap_p1p2_in_entry(e)
        if changed:
            self.modified.add(self.idx)
            if self.sel_kind == "P1":
                self.sel_kind = "P2"
            elif self.sel_kind == "P2":
                self.sel_kind = "P1"
            print("[swap] P1↔P2 aplicado en frame actual.", flush=True)
            return 1
        print("[swap] no había P1/P2 para intercambiar en este frame.", flush=True)
        return 0

    def handle_key(self, k, modifiers=None):
        is_ctrl = modifiers and modifiers.get("ctrl", False)
        is_shift = modifiers and modifiers.get("shift", False)

        # Navegación (A/D/Home/End)
        if k in (ord("d"), ord("D")):
            self.idx = min(self.idx + 1, len(self.entries) - 1)
        elif k in (ord("a"), ord("A")):
            self.idx = max(self.idx - 1, 0)
        elif k == VK_HOME:
            self.idx = 0
        elif k == VK_END:
            self.idx = len(self.entries) - 1

        # Guardado
        elif k in (ord("s"), ord("S")) and not is_ctrl:
            self.save_one(self.idx)
            print("[save] frame guardado (reescribe archivo completo).", flush=True)
        elif (k in (ord("s"), ord("S"))) and is_ctrl:
            self.save_all()
            print("[save] todos los cambios guardados.", flush=True)

        # Crear projectile
        elif k in (ord("n"), ord("N")):
            self.add_projectile_at_cursor()

        # Borrar seleccionado: Supr/Del (todas las variantes) o X — borra P1/P2 o Proj
        elif is_delete_key(k) or k in (ord("x"), ord("X")):
            if self.sel_kind in ("P1", "P2"):
                self._remove_selected_fighter()
                print("[del] fighter eliminado.", flush=True)
            elif isinstance(self.sel_kind, tuple) and self.sel_kind[0] == "PROJ":
                self.delete_selected_projectile()
            else:
                print("[del] nada seleccionado.", flush=True)

        # Nudge flechas
        elif (k in (VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT)) and not is_ctrl:
            step = 10 if is_shift else 1
            if k == VK_UP:
                self.nudge_selected(0, -step)
            elif k == VK_DOWN:
                self.nudge_selected(0, step)
            elif k == VK_LEFT:
                self.nudge_selected(-step, 0)
            elif k == VK_RIGHT:
                self.nudge_selected(step, 0)

        # Resize por teclado: Ctrl+Flechas (Shift=10px)
        elif (k in (VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT)) and is_ctrl:
            step = 10 if is_shift else 1
            bbox = self._get_selected_bbox()
            if bbox is not None:
                x, y, w, h = bbox
                if k == VK_RIGHT:
                    w += step
                elif k == VK_LEFT:
                    w = max(1, w - step)
                elif k == VK_DOWN:
                    h += step
                elif k == VK_UP:
                    h = max(1, h - step)
                img = self._get_image(self.entry())
                ih, iw = img.shape[:2]
                nb = clamp_bbox([x, y, w, h], iw, ih)
                self._set_selected_bbox(nb)
                self.modified.add(self.idx)
                print(f"[resize] {self.sel_kind} -> {nb}", flush=True)

        # Selección rápida
        elif k == ord("1"):
            self.sel_kind = "P1"
        elif k == ord("2"):
            self.sel_kind = "P2"

        # Crear/seleccionar P1/P2 (Shift+1/Shift+2 o fallbacks P/O)
        elif (
            k in (ord("!"),)
            or (k == ord("1") and is_shift)
            or k in (ord("p"), ord("P"))
        ):
            self.create_or_select_p1p2("P1")
        elif (
            k in (ord("@"),)
            or (k == ord("2") and is_shift)
            or k in (ord("o"), ord("O"))
        ):
            self.create_or_select_p1p2("P2")

        # Bloqueo de relación de aspecto
        elif k in (ord("l"), ord("L")):
            self.lock_aspect = not self.lock_aspect
            print(f"[aspect] lock -> {'ON' if self.lock_aspect else 'OFF'}", flush=True)

        # ---- Switch identidades (solo frame actual) ----
        elif k in (ord("t"), ord("T")):
            self.swap_current()

        # Ayuda en CLI
        elif k in (ord("h"), ord("H")):
            print_controls()

        # Salir
        elif k in (ord("q"), ord("Q"), 27):
            return False

        print_status(
            self.idx,
            len(self.entries),
            self.entry(),
            self.idx in self.modified,
            self.lock_aspect,
            self.sel_kind,
        )
        return True


def main():
    ap = argparse.ArgumentParser(
        description="Visor/Editor de bboxes por annotations.jsonl (sin overlay por defecto; estado en CLI)"
    )
    ap.add_argument("--ann", required=True, help="Ruta a annotations.jsonl")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--scale", type=float, default=2.0, help="Escala visual")
    ap.add_argument("--sort", choices=["frame_index", "none"], default="frame_index")
    ap.add_argument(
        "--hud",
        action="store_true",
        help="Mostrar overlay en el frame (por defecto apagado)",
    )
    ap.add_argument(
        "--no-labels",
        action="store_true",
        help="No dibujar textos de P1/P2/Proj sobre las cajas",
    )
    args = ap.parse_args()

    base_dir = os.path.dirname(os.path.abspath(args.ann))
    entries = load_annotations(
        args.ann, sort_key=None if args.sort == "none" else "frame_index"
    )
    if not entries:
        print("No se encontraron entradas válidas en el JSONL.")
        return

    show_hud = bool(args.hud)
    show_labels = not bool(args.no_labels)

    editor = Editor(
        entries, base_dir, args.scale, show_hud=show_hud, show_labels=show_labels
    )
    editor.ann_path = os.path.abspath(args.ann)
    editor.idx = max(0, min(args.start, len(entries) - 1))

    print_controls()
    print_status(
        editor.idx,
        len(entries),
        editor.entry(),
        editor.idx in editor.modified,
        editor.lock_aspect,
        editor.sel_kind,
    )

    while True:
        canvas = editor.render()
        cv2.imshow(editor.win, canvas)
        k = cv2.waitKeyEx(0)

        # Modificadores (si están disponibles en tu OpenCV)
        has_mod = hasattr(cv2, "getModifierKey")
        mods = {
            "ctrl": (
                (cv2.getModifierKey() & cv2.EVENT_FLAG_CTRLKEY) != 0
                if has_mod
                else False
            ),
            "shift": (
                (cv2.getModifierKey() & cv2.EVENT_FLAG_SHIFTKEY) != 0
                if has_mod
                else False
            ),
        }

        if not editor.handle_key(k, modifiers=mods):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
