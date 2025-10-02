# policy/catalog/ken.py
"""
Catálogo de acciones para **Ken** (SFIII: 3rd Strike).

Notas importantes de frame data (TODO completar con tus fuentes):
- Kara Throw: suele hacerse con un normal cancelable hacia throw. En 3S, Ken usa
  típicamente MK como base de kara (verifica si es f+MK o MK puro en tu setup).
  KARA_WINDOW_FRAMES = 1~3 (TODO confirmar).
- Cancels:
  - cr.MK xx Hadouken/SA3: ventana de cancel muy corta (startup/active de cr.MK: TODO).
  - Target Chains (p.ej. MP > HP): timings fijos por chain (TODO).
- Shoryuken invencible al inicio: INVINCIBLE_FRAMES = (TODO).
- Super Art 3 (Shippu Jinrai Kyaku): confirm desde cr.MK o target chain (TODO startup).

Convenciones de IO:
- io.seq([...]) ejecuta una secuencia (usa tus delays por step).
- io.tap("LP") o io.seq(["LP"]) para pulsos rápidos.
- Direcciones: "LEFT", "RIGHT", "UP", "DOWN", y diagonales como "DOWNRIGHT".
"""

from typing import Any, Dict, Callable
from sf3_agent.policy.catalog import register_actions

# Botones / direcciones estándar (ajusta si tu InputIO usa otros nombres)
LEFT, RIGHT, UP, DOWN = "LEFT", "RIGHT", "UP", "DOWN"
P, K = "P", "K"
LP, MP, HP = "LP", "MP", "HP"
LK, MK, HK = "LK", "MK", "HK"

# --------- Frame data (plantilla para documentar) ----------
FRAME_DATA = {
    "kara_throw": {
        "normal": "MK",  # TODO confirmar si es MK o f+MK la mejor kara
        "window_frames": None,  # TODO (1~3 típico)
        "notes": "Cancelar MK (o f+MK) hacia LP+LK para extender rango.",
    },
    "crMK": {
        "startup": None,
        "active": None,
        "recovery": None,
        "cancel_window": "tight",  # texto indicativo si no tienes números aún
        "notes": "Confirmar a SA3 en hit; en block espaciado es relativamente seguro.",
    },
    "dpP": {
        "invincible_start_frames": None,  # TODO
        "notes": "Usar como anti-air principal. Fuerte (HP) más daño/altos riesgos.",
    },
    "SA3": {
        "name": "Shippu Jinrai Kyaku",
        "startup": None,
        "invuln": None,
        "notes": "Confirm desde cr.MK o MP>HP target chain.",
    },
}


def _safe(io: Any, method: str, *args, **kw):
    fn = getattr(io, method, None)
    if callable(fn):
        return fn(*args, **kw)


# --------- Normales útiles ----------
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
def hadouken_p(io: Any):
    _safe(io, "seq", [DOWN, RIGHT, P])  # qcf + P


def shoryuken_p(io: Any):
    _safe(io, "seq", [RIGHT, DOWN, "DOWNRIGHT", P])  # dp + P


def tatsumaki_k(io: Any):
    _safe(io, "seq", [DOWN, LEFT, K])  # qcb + K


# --------- Supers ----------
def super_art3(io: Any):
    _safe(io, "seq", [DOWN, RIGHT, DOWN, RIGHT, K])  # qcf qcf + K (Shippu)


# --------- Kara Throw (plantilla) ----------
def kara_throw(io: Any):
    # TODO si usas f+MK como kara base: io.seq(["RIGHT+MK", "LP+LK"])
    # Aquí suponemos MK kara: MK~throw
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
    "hadouken_p": hadouken_p,
    "shoryuken_p": shoryuken_p,
    "tatsumaki_k": tatsumaki_k,
    # supers
    "super_art3": super_art3,
    # kara
    "kara_throw": kara_throw,
    # metadatos
    "_FRAME_DATA": lambda io: FRAME_DATA,  # acceso cómodo desde tooling
}

register_actions("ken", ACTIONS)
