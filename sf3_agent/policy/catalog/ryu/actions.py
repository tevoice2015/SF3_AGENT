# policy/catalog/ryu/actions.py
"""
Catálogo de acciones para Ryu (FBNeo / SF3 3rd Strike).
Cada acción es (io) -> None.

Notas de timings:
- Hadouken (qcf+P): ideal 3~4 ticks por dirección si tu InputIO usa delays por step.
- Shoryuken (dp+P): forward, down, down-forward + P.
- Tatsumaki (qcb+K).
- Super Art (SA1 por ejemplo): qcf, qcf + P (ajustar a tu configuraci��n real).
"""
from typing import Any, Dict, Callable

from sf3_agent.policy.catalog import register_actions

# ---- Botones/dirs estándar (ajusta nombres a tu InputIO) ----
LEFT, RIGHT, UP, DOWN = "LEFT", "RIGHT", "UP", "DOWN"
P, K = "P", "K"
LP, MP, HP = "LP", "MP", "HP"
LK, MK, HK = "LK", "MK", "HK"


def _safe(io: Any, method: str, *args, **kw):
    fn = getattr(io, method, None)
    if callable(fn):
        return fn(*args, **kw)


def walk_forward(io: Any):
    _safe(io, "seq", [RIGHT, RIGHT])


def walk_back(io: Any):
    _safe(io, "seq", [LEFT, LEFT])


def crouch(io: Any):
    _safe(io, "seq", [DOWN])


def jump_forward(io: Any):
    _safe(io, "seq", [UP, RIGHT])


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


# --------- Specials ----------
def hadouken_p(io: Any):
    # qcf + P
    _safe(io, "seq", [DOWN, RIGHT, P])


def shoryuken_p(io: Any):
    # dp + P : forward, down, down-forward
    _safe(io, "seq", [RIGHT, DOWN, "DOWNRIGHT", P])


def tatsumaki_k(io: Any):
    # qcb + K
    _safe(io, "seq", [DOWN, LEFT, K])


# --------- Super Arts (ejemplo SA1: qcf qcf + P) ----------
def super_art1(io: Any):
    _safe(io, "seq", [DOWN, RIGHT, DOWN, RIGHT, P])


# --------- Kara / Cancels (placeholder) ----------
def kara_throw(io: Any):
    _safe(io, "seq", [MK, "LP+LK"])


ACTIONS: Dict[str, Callable[[Any], None]] = {
    "walk_fwd": walk_forward,
    "walk_back": walk_back,
    "crouch": crouch,
    "jump_fwd": jump_forward,
    "jab": jab,
    "strong": strong,
    "fierce": fierce,
    "short": short,
    "forward_k": forward_k,
    "roundhouse": roundhouse,
    "hadouken_p": hadouken_p,
    "shoryuken_p": shoryuken_p,
    "tatsumaki_k": tatsumaki_k,
    "super_art1": super_art1,
    "kara_throw": kara_throw,
}

# Registrar catálogo público
register_actions("ryu", ACTIONS)
