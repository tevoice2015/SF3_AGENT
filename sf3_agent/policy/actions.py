# policy/actions.py
from __future__ import annotations
from typing import Dict, List, Tuple, Iterable, Optional

"""
Catálogo de acciones + resolución a teclas físicas.
- Vocabulario lógico N/F/B/U/D/DF/DB/UF/UB
- Movimiento, defensa, normales, throws, especiales, supers
- Mixups, jump-ins “afinados”, kara-throws y cadenas
- resolve_action_sequence() => [([keys simultáneos], ms), .]
"""

# -------------------- 1) Bindings (ajusta si tu mapeo difiere) --------------------
# Nota importante sobre keymaps:
# - Por compatibilidad histórica existía un único mapeo global KEYS.
# - Para permitir dos jugadores en el mismo proceso sin “espejo”,
#   definimos KEYS_P1 y KEYS_P2, y hacemos que los resolutores acepten
#   un parámetro opcional 'keys'. Si no se pasa, se usa KEYS_P1 (default).

KeyMap = Dict[str, str | None]

# Default P1 bindings (flechas + ASDZXC)
KEYS_P1: KeyMap = {
    "LEFT": "left",
    "RIGHT": "right",
    "UP": "up",
    "DOWN": "down",
    "LP": "a",  # jab
    "MP": "s",  # strong
    "HP": "d",  # fierce
    "LK": "z",  # short
    "MK": "x",  # forward
    "HK": "c",  # roundhouse
    "PP": None,  # macros opcionales
    "KK": None,
}

# Default P2 bindings (fila FH/TG + UIOJKL)
KEYS_P2: KeyMap = {
    "LEFT": "f",
    "RIGHT": "h",
    "UP": "t",
    "DOWN": "g",
    "LP": "u",  # jab
    "MP": "i",  # strong
    "HP": "o",  # fierce
    "LK": "j",  # short
    "MK": "k",  # forward
    "HK": "l",  # roundhouse
    "PP": None,  # macros opcionales
    "KK": None,
}

# Mantener compatibilidad: KEYS apunta al mapeo P1 por defecto
KEYS: KeyMap = KEYS_P1

# -------------------- 2) Direcciones lógicas --------------------
DIR_TOKENS = {"N", "F", "B", "U", "D", "DF", "DB", "UF", "UB"}


def _resolve_dir(
    token: str, facing_right: bool, *, keys: Optional[KeyMap] = None
) -> List[str]:
    keys = keys or KEYS
    if token == "N":
        return []
    if token == "U":
        return [keys["UP"]]
    if token == "D":
        return [keys["DOWN"]]
    F = keys["RIGHT"] if facing_right else keys["LEFT"]
    B = keys["LEFT"] if facing_right else keys["RIGHT"]
    if token == "F":
        return [F]
    if token == "B":
        return [B]
    if token == "DF":
        return [keys["DOWN"], F]
    if token == "DB":
        return [keys["DOWN"], B]
    if token == "UF":
        return [keys["UP"], F]
    if token == "UB":
        return [keys["UP"], B]
    raise ValueError(f"Dirección desconocida: {token}")


# -------------------- 3) Orientación utilitaria --------------------
def compute_facing_right(self_cx: float, opp_cx: float) -> bool:
    return opp_cx > self_cx


# -------------------- 4) Helpers de pasos --------------------
def tap(token_or_btn: str, ms: int) -> Tuple[Iterable[str], int]:
    return ({token_or_btn}, ms)


def tap2(a: str, b: str, ms: int) -> Tuple[Iterable[str], int]:
    return ({a, b}, ms)


def tap3(a: str, b: str, c: str, ms: int) -> Tuple[Iterable[str], int]:
    return ({a, b, c}, ms)


def jump_normal(dir_token: str, btn: str, rise_delay_ms: int = 45, press_ms: int = 60):
    # 1) despegue, 2) espera “rise” en neutral, 3) botón en el aire
    steps = [tap(dir_token, 60)]
    if rise_delay_ms and rise_delay_ms > 0:
        steps.append(tap("N", rise_delay_ms))  # sin teclas
    steps.append(tap(btn, press_ms))
    return steps


# -------------------- 5) Catálogo base --------------------
MOVE_ACTIONS = {
    "IDLE": [tap("N", 50)],
    "WALK_F": [tap("F", 80)],
    "WALK_B": [tap("B", 80)],
    "CROUCH": [tap("D", 60)],
    "JUMP_NEUT": [tap("U", 60)],
    "JUMP_FWD": [tap("UF", 60)],
    "JUMP_BACK": [tap("UB", 60)],
    "DASH_FWD": [tap("F", 40), tap("F", 40)],
    "DASH_BACK": [tap("B", 40), tap("B", 40)],
}

DEF_ACTIONS = {
    "PARRY_HIGH": [tap("F", 40)],
    "PARRY_LOW": [tap("D", 40)],
    "BLOCK_HIGH": [tap("B", 420)],
    "BLOCK_LOW": [tap2("D", "B", 420)],
}

STAND_NORMALS = {
    "ST_LP": [tap("LP", 45)],
    "ST_MP": [tap("MP", 60)],
    "ST_HP": [tap("HP", 80)],
    "ST_LK": [tap("LK", 40)],
    "ST_MK": [tap("MK", 70)],
    "ST_HK": [tap("HK", 85)],
    "UOH": [tap2("MP", "MK", 60)],  # universal overhead
}

CROUCH_NORMALS = {
    "CR_LP": [tap2("D", "LP", 45)],
    "CR_MP": [tap2("D", "MP", 60)],
    "CR_HP": [tap2("D", "HP", 80)],
    "CR_LK": [tap2("D", "LK", 40)],
    "CR_MK": [tap2("D", "MK", 70)],
    "CR_HK": [tap2("D", "HK", 85)],
}

# Normales de salto (afinadas)
JUMP_NEUT_NORMALS = {
    "JN_LP": jump_normal("U", "LP", 40, 55),
    "JN_MP": jump_normal("U", "MP", 45, 60),
    "JN_HP": jump_normal("U", "HP", 50, 70),
    "JN_LK": jump_normal("U", "LK", 40, 55),
    "JN_MK": jump_normal("U", "MK", 45, 60),
    "JN_HK": jump_normal("U", "HK", 55, 75),
}
JUMP_FWD_NORMALS = {
    "JF_LP": jump_normal("UF", "LP", 35, 50),
    "JF_MP": jump_normal("UF", "MP", 40, 55),
    "JF_HP": jump_normal("UF", "HP", 55, 75),
    "JF_LK": jump_normal("UF", "LK", 35, 50),
    "JF_MK": jump_normal("UF", "MK", 45, 60),
    "JF_HK": jump_normal("UF", "HK", 60, 80),
}
JUMP_BACK_NORMALS = {
    "JB_LP": jump_normal("UB", "LP", 35, 50),
    "JB_MP": jump_normal("UB", "MP", 40, 55),
    "JB_HP": jump_normal("UB", "HP", 55, 70),
    "JB_LK": jump_normal("UB", "LK", 35, 50),
    "JB_MK": jump_normal("UB", "MK", 45, 60),
    "JB_HK": jump_normal("UB", "HK", 60, 80),
}
JUMP_NORMALS: Dict[str, List[Tuple[Iterable[str], int]]] = {}
JUMP_NORMALS.update(JUMP_NEUT_NORMALS)
JUMP_NORMALS.update(JUMP_FWD_NORMALS)
JUMP_NORMALS.update(JUMP_BACK_NORMALS)

THROWS = {
    "THROW_FWD": [tap3("F", "LP", "LK", 60)],
    "THROW_NEUT": [tap2("LP", "LK", 60)],
    "THROW_BACK": [tap3("B", "LP", "LK", 60)],
}

SPECIALS = {
    # Hadouken / Shoryu / Tatsu
    # Genéricos (compat)
    "QCF_P": [tap("D", 50), tap("DF", 50), tap2("F", "LP", 60)],
    "QCF_K": [tap("D", 50), tap("DF", 50), tap2("F", "LK", 60)],
    "DP_P": [tap("F", 50), tap("D", 50), tap2("DF", "LP", 60)],
    "QCB_K": [tap("D", 50), tap("DB", 50), tap2("B", "LK", 60)],
    # Específicos por botón (para policies que piden QCF_MP, etc.)
    "QCF_LP": [tap("D", 50), tap("DF", 50), tap2("F", "LP", 60)],
    "QCF_MP": [tap("D", 50), tap("DF", 50), tap2("F", "MP", 60)],
    "QCF_HP": [tap("D", 50), tap("DF", 50), tap2("F", "HP", 60)],
    "QCF_LK": [tap("D", 50), tap("DF", 50), tap2("F", "LK", 60)],
    "QCF_MK": [tap("D", 50), tap("DF", 50), tap2("F", "MK", 60)],
    "QCF_HK": [tap("D", 50), tap("DF", 50), tap2("F", "HK", 60)],
    "DP_LP": [tap("F", 50), tap("D", 50), tap2("DF", "LP", 60)],
    "DP_MP": [tap("F", 50), tap("D", 50), tap2("DF", "MP", 60)],
    "DP_HP": [tap("F", 50), tap("D", 50), tap2("DF", "HP", 60)],
    "QCB_P": [tap("D", 50), tap("DB", 50), tap2("B", "LP", 60)],
    "QCB_LK": [tap("D", 50), tap("DB", 50), tap2("B", "LK", 60)],
    "QCB_MK": [tap("D", 50), tap("DB", 50), tap2("B", "MK", 60)],
    "QCB_HK": [tap("D", 50), tap("DB", 50), tap2("B", "HK", 60)],
}

SUPERS = {
    "SUPER_QCF2_P": [
        tap("N", 20),  # suelta todo 1–2 frames
        tap("DB", 30),  # rompe posible 6,2,3 si venías yendo hacia delante
        # 236 236 SIN botón
        tap("D", 40),
        tap("DF", 40),
        tap("F", 40),
        tap("D", 40),
        tap("DF", 40),
        tap("F", 40),
        tap("N", 8),  # despega direcciones
        tap("LP", 60),  # golpe al final (puedes usar "HP" si prefieres)
    ],
    "SUPER_QCF2_K": [
        tap("D", 50),
        tap("DF", 50),
        tap("F", 50),
        tap("D", 50),
        tap("DF", 50),
        tap2("F", "LK", 60),
    ],
    "SUPER_QCB2_P": [
        tap("D", 50),
        tap("DB", 50),
        tap("B", 50),
        tap("D", 50),
        tap("DB", 50),
        tap2("B", "LP", 60),
    ],
}


# --- Jump-ins de precisión (deep/shallow) ---
JUMPINS = {
    "JF_MK_DEEP": [tap("UF", 60), tap("MK", 55)],
    "JF_MK_SHALLOW": [tap("UF", 60), tap("MK", 40)],
    "JF_HK_DEEP": [tap("UF", 60), tap("HK", 70)],
    "JF_HK_SHALLOW": [tap("UF", 60), tap("HK", 45)],
}

# --- Mixups compuestos ---
MIXUPS = {
    "MIXUP_DASH_THROW": [
        tap("F", 40),
        tap("F", 40),
        tap3("F", "LP", "LK", 60),
    ],  # dash → throw
    "MIXUP_DASH_LOW": [tap("F", 40), tap("F", 40), tap2("D", "LK", 50)],  # dash → low
    "MIXUP_DASH_BLOCK": [
        tap("F", 40),
        tap("F", 40),
        tap2("D", "B", 120),
    ],  # dash → block bajo
    "MIXUP_DASH_UOH": [tap("F", 40), tap("F", 40), tap2("MP", "MK", 60)],  # dash → UOH
}

# --- Kara-throws (Ryu correcto: 6MP~throw) ---
KARAS = {
    # Ventana tensa (ajusta 10–20 ms según emulador)
    "RYU_KARA_THROW_FWD_TIGHT": [
        tap2("F", "MP", 12),
        tap3("F", "LP", "LK", 60),
    ],
    # Versión más estable
    "RYU_KARA_THROW_FWD": [
        tap2("F", "MP", 18),
        tap3("F", "LP", "LK", 60),
    ],
}

# --- Cadenas/cancels de Ryu (3rd Strike) ---
CHAINS = {
    "CHAIN_CR_MK_XX_HADOUKEN": [
        tap2("D", "MK", 60),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "MP", 50),
    ],
    "CHAIN_ST_LP_XX_DP_LP": [
        tap("LP", 35),
        tap("F", 30),
        tap("D", 35),
        tap2("DF", "LP", 45),
    ],
    "CHAIN_CR_HP_XX_QCB_HK": [
        tap2("D", "HP", 80),
        tap("D", 40),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_ST_MK_XX_HADOUKEN": [
        tap("MK", 70),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_ST_MK_XX_QCB_HK": [
        tap("MK", 70),
        tap("D", 40),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_ST_MK_XX_DP_HP": [
        tap("MK", 70),
        tap("F", 35),
        tap("D", 40),
        tap2("DF", "HP", 50),
    ],
    "CHAIN_ST_MK_XX_QCF_LK": [
        tap("MK", 70),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
    "CHAIN_CR_LK_XX_DP_LP": [
        tap2("D", "LK", 40),
        tap("DF", 35),
        tap2("F", "LP", 45),
    ],
    "CHAIN_CR_MK_XX_QCB_HK": [
        tap2("D", "MK", 60),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_CR_MK_XX_DP_HP": [
        tap2("D", "MK", 60),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_CR_MK_XX_QCF_LK": [
        tap2("D", "MK", 60),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
    "CHAIN_CR_LK_LK_XX_SA1": [
        # 1er light (agachado)
        tap2("D", "LK", 35),
        tap("D", 18),  # micro hold para encadenar
        # 2º light
        tap2("D", "LK", 33),
        # Pre-buffer + super estricto (igual que la SUPER_QCF2_P de arriba)
        # tap("N", 10),
        # tap("DB", 25),
        tap("D", 38),
        tap("DF", 38),
        tap("F", 38),
        tap("D", 38),
        tap("DF", 38),
        tap2("F", "LP", 60),
    ],
    "CHAIN_CR_LK_XX_SA1": [
        # 1er light (agachado) debe haber sido confirmado
        # tap("D", 18),                    # micro hold para encadenar
        # 2º light
        tap2("D", "LK", 33),
        # Pre-buffer + super estricto (igual que la SUPER_QCF2_P de arriba)
        tap("D", 38),
        tap("DF", 38),
        tap("F", 38),
        tap("D", 38),
        tap("DF", 38),
        tap2("F", "LP", 60),
    ],
    "CHAIN_ST_MP_XX_HADOUKEN": [
        tap("MP", 50),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "MP", 50),
    ],
    "CHAIN_ST_MP_XX_QCB_HK": [
        tap("MP", 50),
        tap("D", 40),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_ST_MP_XX_DP_HP": [
        tap("MP", 50),
        tap("F", 35),
        tap("D", 40),
        tap2("DF", "HP", 50),
    ],
    "CHAIN_ST_MP_XX_QCF_LK": [
        tap("MP", 50),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
    "CHAIN_ST_HP_XX_HADOUKEN": [
        tap("HP", 60),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_ST_HP_XX_QCB_HK": [
        tap("HP", 60),
        tap("D", 40),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_ST_HP_XX_DP_HP": [
        tap("HP", 60),
        tap("F", 35),
        tap("D", 40),
        tap2("DF", "HP", 50),
    ],
    "CHAIN_ST_HP_XX_QCF_LK": [
        tap("HP", 60),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
    "CHAIN_CR_LP_XX_DP_LP": [
        tap2("D", "LP", 35),
        tap("DF", 35),
        tap2("F", "LP", 45),
    ],
    "CHAIN_CR_MP_XX_HADOUKEN": [
        tap2("D", "MP", 55),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_CR_MP_XX_QCB_HK": [
        tap2("D", "MP", 55),
        tap("DB", 40),
        tap2("B", "HK", 60),
    ],
    "CHAIN_CR_MP_XX_DP_HP": [
        tap2("D", "MP", 55),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_CR_MP_XX_QCF_LK": [
        tap2("D", "MP", 55),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
    "CHAIN_CR_HP_XX_HADOUKEN": [
        tap2("D", "HP", 70),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_JI_HK_CR_MK_XX_HADOUKEN": [
        tap("UF", 60),
        tap("HK", 70),
        tap2("D", "MK", 60),
        tap("D", 40),
        tap("DF", 40),
        tap2("F", "MP", 50),
    ],
    "CHAIN_CR_HP_XX_DP_HP": [
        tap2("D", "HP", 70),
        tap("DF", 40),
        tap2("F", "HP", 50),
    ],
    "CHAIN_CR_HP_XX_QCF_LK": [
        tap2("D", "HP", 70),
        tap("DF", 40),
        tap2("F", "LK", 50),
    ],
}

# --- Variantes SA3 (Denjin) con holds robustos ---
# Nota: mantenemos 'F+LP' durante la carga y añadimos un paso 'N' corto para soltar de forma fiable.
# Los labels 400/800/1200 mapean a holds un poco más largos para compensar latencias típicas.
SA3_HOLDS = {
    "RYU_SA3_HOLD_400": SUPERS["SUPER_QCF2_P"] + [tap2("F", "LP", 500), tap("N", 40)],
    "RYU_SA3_HOLD_800": SUPERS["SUPER_QCF2_P"] + [tap2("F", "LP", 1100), tap("N", 40)],
    "RYU_SA3_HOLD_1200": SUPERS["SUPER_QCF2_P"] + [tap2("F", "LP", 1600), tap("N", 40)],
}

# -------------------- 6) Catálogo combinado --------------------
ACTIONS: Dict[str, List[Tuple[Iterable[str], int]]] = {}
ACTIONS.update(MOVE_ACTIONS)
ACTIONS.update(DEF_ACTIONS)
ACTIONS.update(STAND_NORMALS)
ACTIONS.update(CROUCH_NORMALS)
ACTIONS.update(JUMP_NORMALS)
ACTIONS.update(THROWS)
ACTIONS.update(SPECIALS)
ACTIONS.update(SUPERS)
ACTIONS.update(JUMPINS)
ACTIONS.update(MIXUPS)
ACTIONS.update(KARAS)
ACTIONS.update(CHAINS)
ACTIONS.update(SA3_HOLDS)

# Catálogo estable para ML (ACTIONS_V1)
# Política de cambios: solo agregar al FINAL; no reordenar ni renombrar entradas existentes.
ACTIONS_V1: List[str] = [
    "IDLE",
    "WALK_FWD",
    "WALK_BACK",
    "CROUCH",
    "JUMP_FWD",
    "JUMP_BACK",
    "BLOCK_HIGH",
    "BLOCK_LOW",
    "ST_LP",
    "ST_MP",
    "ST_HP",
    "ST_LK",
    "ST_MK",
    "ST_HK",
    "CR_LK",
    "CR_MK",
    "THROW_FWD",
    "QCF_P",
    "QCB_P",
    "DP_P",
    "DASH_FWD",
    "DASH_BACK",
]


def action_index(name: str) -> int:
    try:
        return ACTIONS_V1.index(name)
    except ValueError as exc:
        raise KeyError(f"Unknown action name: {name}") from exc


def action_name(idx: int) -> str:
    if not (0 <= idx < len(ACTIONS_V1)):
        raise IndexError(f"Action index out of range: {idx}")
    return ACTIONS_V1[idx]


# Aliases de supers para invocación directa
ACTIONS["RYU_SA1_P"] = SUPERS["SUPER_QCF2_P"]
ACTIONS["RYU_SA2_P"] = SUPERS["SUPER_QCF2_P"]
ACTIONS["RYU_SA3_P"] = SUPERS["SUPER_QCF2_P"]

# --- Aliases esperados por la policy (walk) ---
ACTIONS["WALK_FWD"] = ACTIONS["WALK_F"]
ACTIONS["WALK_BWD"] = ACTIONS["WALK_B"]
ACTIONS["WALK_BACK"] = ACTIONS["WALK_B"]  # por si la policy usa BACK en vez de BWD


ACTION_LIST: List[str] = list(ACTIONS.keys())

GROUPS = {
    "movement": list(MOVE_ACTIONS.keys()),
    "defense": list(DEF_ACTIONS.keys()),
    "stand": list(STAND_NORMALS.keys()),
    "crouch": list(CROUCH_NORMALS.keys()),
    "jump": list(JUMP_NORMALS.keys()),
    "throw": list(THROWS.keys()),
    "special": list(SPECIALS.keys()),
    "super": list(SUPERS.keys()),
    "jumpin": list(JUMPINS.keys()),
    "mixup": list(MIXUPS.keys()),
    "kara": list(KARAS.keys()),
    "chain": list(CHAINS.keys()),
    "sa3_hold": [k for k in ACTIONS.keys() if k.startswith("RYU_SA3_HOLD_")],
}


# -------------------- 7) Resolución a teclas físicas --------------------
def _resolve_step_tokens(
    tokens: Iterable[str], facing_right: bool, *, keys: Optional[KeyMap] = None
) -> List[str]:
    keys = keys or KEYS
    dirs: List[str] = []
    btns: List[str] = []
    for t in tokens:
        if t in DIR_TOKENS:
            dirs += _resolve_dir(t, facing_right, keys=keys)
        else:
            key = keys.get(t)
            if key is None:
                # Fallback macros PP/KK si no existen
                if t == "PP":
                    btns += [keys["LP"], keys["MP"]]
                elif t == "KK":
                    btns += [keys["LK"], keys["MK"]]
                else:
                    raise ValueError(f"Botón no mapeado: {t}")
            else:
                btns.append(key)
    out: List[str] = []
    for k in dirs + btns:
        if k not in out:
            out.append(k)
    return out


def resolve_action_sequence(
    action: str, facing_right: bool, *, keys: Optional[KeyMap] = None
) -> List[Tuple[List[str], int]]:
    if action not in ACTIONS:
        raise KeyError(f"Acción desconocida: {action}")
    seq = ACTIONS[action]
    out: List[Tuple[List[str], int]] = []
    for tokens, ms in seq:
        step_keys = _resolve_step_tokens(tokens, facing_right, keys=keys)
        out.append((step_keys, ms))
    return out
