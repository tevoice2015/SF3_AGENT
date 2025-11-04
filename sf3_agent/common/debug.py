# common/debug.py
"""
Logger unificado para SF3 con niveles, categorías, rate limit, y compat de prints legacy.

Uso rápido:
    from sf3_agent.common.debug import dbg, DBG

    dbg.info("arrancando", model=model_path)
    dbg.cat("classes").every(15).log({"fighter": 2, "projectile": 1})
    DBG("mensaje legacy compatible")  # alias de dbg.info(...)

Variables de entorno:
    SF3_DEBUG=0|1                   Activa logging INFO+ por defecto (0=off, 1=on)
    SF3_DEBUG_VERBOSE=0|1           Fuerza logs verbosos (incluye DEBUG)
    SF3_DEBUG_FORCE=0|1             Ignora rate limits de categorías
    SF3_DEBUG_RATE=15               Rate por defecto (cada N frames) para .every(N)
    SF3_DEBUG_CATS=classes,proj,... Categorías explícitas a mostrar (coma-sep). Si se setea, filtra.
    SF3_DEBUG_HIDE=foo,bar          Oculta categorías específicas
    SF3_DEBUG_TS=0|1                Preprende timestamps
"""

from __future__ import annotations
import json
import os
import sys
import time
from typing import Dict, Optional


# ---------- helpers de entorno ----------
def _b(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def _i(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _split(name: str) -> Optional[set]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return {s.strip().lower() for s in raw.split(",") if s.strip()}


# ---------- color opcional ----------
def _color(code: int, s: str) -> str:
    if not sys.stdout.isatty():
        return s
    return f"\033[{code}m{s}\033[0m"


# ---------- núcleo ----------
class _Cat:
    def __init__(self, parent: "Debug", name: str):
        self.p = parent
        self.name = name
        self._every_n = None
        self._last_idx = 0

    def every(self, n: int) -> "_Cat":
        self._every_n = max(1, int(n))
        return self

    def log(self, *args, **kw):
        """Log con categoría y rate, respeta filtros/envs."""
        is_defense = self.name == "defense"
        if not is_defense and not self.p._enabled():
            return
        if not is_defense and not self.p._cat_enabled(self.name):
            return
        if not self.p.force and self._every_n:
            cur = self.p.frame_index
            if cur <= self._last_idx:
                self._last_idx = 0  # resync si frame_index no avanzó
            if cur % self._every_n != 0:
                return
            self._last_idx = cur
        self.p._emit("INFO", self.name, *args, **kw)

    def debug(self, *args, **kw):  # verbose
        if self.p.verbose:
            self.log(*args, **kw)


class Debug:
    def __init__(self):
        # flags
        self.enabled = _b("SF3_DEBUG", True)
        self.verbose = _b("SF3_DEBUG_VERBOSE", False)
        self.force = _b("SF3_DEBUG_FORCE", False)
        self.rate_def = _i("SF3_DEBUG_RATE", 15)
        self.ts = _b("SF3_DEBUG_TS", False)
        self.allow = _split("SF3_DEBUG_CATS")  # si set, filtra por allowlist
        self.hide = _split("SF3_DEBUG_HIDE")

        self._cats: Dict[str, _Cat] = {}
        self.frame_index: int = 0  # puede actualizarse desde el loop

    # compat rápida con prints sueltos
    def info(self, *args, **kw):
        if self._enabled():
            self._emit("INFO", None, *args, **kw)

    def warn(self, *args, **kw):
        if self._enabled():
            self._emit("WARN", None, *args, **kw)

    def error(self, *args, **kw):
        self._emit("ERR", None, *args, **kw)

    def debug(self, *args, **kw):
        if self.verbose:
            self._emit("DBG", None, *args, **kw)

    def cat(self, name: str) -> _Cat:
        key = name.strip().lower()
        c = self._cats.get(key)
        if c is None:
            c = _Cat(self, key)
            # rate default para categorías
            c._every_n = self.rate_def
            self._cats[key] = c
        return c

    # internos
    def _enabled(self) -> bool:
        return self.enabled or self.verbose or self.force

    def _cat_enabled(self, name: str) -> bool:
        nm = (name or "").lower()
        if self.hide and nm in self.hide:
            return False
        if self.allow is not None and nm not in self.allow:
            return False
        return True

    def _emit(self, level: str, cat: Optional[str], *args, **kw):
        allowed = (cat or "").lower() == "defense"
        if not allowed:
            return
        try:
            prefix = ""
            if self.ts:
                prefix += time.strftime("[%H:%M:%S] ")
            if cat:
                tag = f"{level}:{cat}"
            else:
                tag = level
            if level in ("ERR", "WARN"):
                tag = _color(31 if level == "ERR" else 33, tag)
            else:
                tag = _color(36 if level == "DBG" else 37, tag)

            # soporte dicts bonitos
            parts = []
            for a in args:
                if isinstance(a, (dict, list, tuple)):
                    parts.append(json.dumps(a, ensure_ascii=False))
                else:
                    parts.append(str(a))
            for k, v in kw.items():
                if isinstance(v, (dict, list, tuple)):
                    parts.append(f"{k}={json.dumps(v, ensure_ascii=False)}")
                else:
                    parts.append(f"{k}={v}")
            line = prefix + tag + " " + " ".join(parts)
            print(line, flush=True)
        except Exception:
            # jamás romper la ejecución por un print
            pass


# instancia global
dbg = Debug()


# alias legacy
def DBG(*args, **kw):
    """Compatibilidad para prints sueltos: usa nivel INFO."""
    dbg.info(*args, **kw)
