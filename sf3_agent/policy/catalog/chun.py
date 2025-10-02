# policy/catalog/chun.py
"""
Catálogo de acciones para **Chun-Li** (SFIII: 3rd Strike).

Frame data crítica (TODO completar):
- Kara Throw: Chun tiene kara poderosa (TODO confirmar normal exacto y ventana).
- cr.MK / back+HP: confirms frecuentes a SA2 (Houyokusen). Ventana de cancel apretada.
- Kikoken (qcf+P): zoneo y control de ritmo.
- Spinning Bird Kick (SBK): en 3S suele ser carga (↓ ~ ↑ + K); según tu InputIO quizá requiera soporte de "carga".
- SA2 (Houyokusen): confirm en hit, muy +frames on hit; rutas extendidas (TODO).

Convenciones de IO:
- io.seq([...]) / io.tap("...") como en otros catálogos.
- Para “cargas”, puedes simular con placeholders si tu IO no soporta HOLD:
  p.ej. io.seq(["HOLD_DOWN", "UP", K])  # TODO: solo si tu IO entiende estas etiquetas.
"""

from typing import Any, Dict, Callable
from sf3_agent.policy.catalog import register_actions

LEFT, RIGHT, UP, DOWN = "LEFT", "RIGHT", "UP", "DOWN"
P, K = "P", "K"
LP, MP, HP = "LP", "MP", "HP"
LK, MK, HK = "LK", "MK", "HK"

FRAME_DATA = {
    "kara_throw": {
        "normal": None,  # TODO: especificar normal base
        "window_frames": None,  # TODO
        "notes": "Chun tiene una de las mejores kara throws; documentar normal exacto y timing.",
    },
    "confirm": {
        "buttons": ["cr.MK", "b+HP"],  # ejemplos
        "cancel_to": "SA2",
        "window": "tight",  # TODO números
        "notes": "Confirm a SA2 en hit; en block conservar presión/espaciado.",
    },
    "SA2": {
        "name": "Houyokusen",
        "startup": None,
        "invuln": None,
        "notes": "Confirm universal en kit de Chun; revisar rutas post SA2.",
    },
}


def _safe(io: Any, method: str, *args, **kw):
    fn = getattr(io, method, None)
    if callable(fn):
        return fn(*args, **kw)


# --------- Normales ----------
def jab(io: Any):
    _safe(io, "tap", LP) or _safe(io, "seq", [LP])


def strong(io: Any):
    _safe(io, "tap", MP) or _safe(io, "seq", [MP])


def fierce(io: Any):
    _safe(io, "tap", HP) or _safe(io, "seq", [HP])


def short(io: Any):
    _safe(io, "tap", LK) or _safe(io, "seq", [LK])


def forward_k(io: Any):
    _safe(io, "tap", MK) or _safe(io, "seq", [MK])


def roundhouse(io: Any):
    _safe(io, "tap", HK) or _safe(io, "seq", [HK])


def walk_forward(io: Any):
    _safe(io, "seq", [RIGHT, RIGHT])


def walk_back(io: Any):
    _safe(io, "seq", [LEFT, LEFT])


def crouch(io: Any):
    _safe(io, "seq", [DOWN])


def jump_forward(io: Any):
    _safe(io, "seq", [UP, RIGHT])


# --------- Specials ----------
def kikoken_p(io: Any):
    _safe(io, "seq", [DOWN, RIGHT, P])  # qcf + P


def sbk_k(io: Any):
    # Placeholder de SBK. Si tu IO soporta “cargas”, reemplaza por HOLD_DOWN/UP.
    # _safe(io, "seq", ["HOLD_DOWN(40ms)", "UP", K])
    _safe(io, "seq", [DOWN, LEFT, K])  # qcb+K como aproximación temporal


# (Chun tiene Hyakuretsu Kyaku/Lightning Legs por mashing: requiere soporte específico en tu IO)


# --------- Super Arts ----------
def super_art2(io: Any):
    _safe(
        io, "seq", [DOWN, RIGHT, DOWN, RIGHT, K]
    )  # qcf qcf + K (Houyokusen, si K asignado)


def kara_throw(io: Any):
    # TODO: documentar normal base exacta. Ejemplo placeholder:
    _safe(io, "seq", [MK, "LP+LK"])


ACTIONS: Dict[str, Callable[[Any], None]] = {
    # movimiento / posición
    "walk_fwd": walk_forward,
    "walk_back": walk_back,
    "crouch": crouch,
    "jump_fwd": jump_forward,
    # normals
    "jab": jab,
    "strong": strong,
    "fierce": fierce,
    "short": short,
    "forward_k": forward_k,
    "roundhouse": roundhouse,
    # specials
    "kikoken_p": kikoken_p,
    "sbk_k": sbk_k,
    # supers
    "super_art2": super_art2,
    # kara
    "kara_throw": kara_throw,
    # metadatos
    "_FRAME_DATA": lambda io: FRAME_DATA,
}

register_actions("chun", ACTIONS)
