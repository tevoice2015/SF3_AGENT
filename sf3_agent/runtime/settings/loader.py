import yaml
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from .schema import AppSettings


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Lee YAML tolerante a encoding en Windows."""
    if not path.exists():
        return {}
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = path.read_text(encoding=enc)
            return yaml.safe_load(text) or {}
        except UnicodeDecodeError:
            continue
    # última chance: reemplaza caracteres inválidos
    text = path.read_text(encoding="utf-8", errors="replace")
    return yaml.safe_load(text) or {}


def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _dotset_to_dict(pairs: Sequence[str]) -> Dict[str, Any]:
    root: Dict[str, Any] = {}
    for kv in pairs:
        if "=" not in kv:
            raise ValueError(f"--set inválido: {kv}")
        key, val = kv.split("=", 1)
        sval: Any = val
        lval = val.lower()
        if lval in ("true", "false"):
            sval = lval == "true"
        else:
            try:
                sval = int(val)
            except ValueError:
                try:
                    sval = float(val)
                except ValueError:
                    pass
        cur = root
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = sval
    return root


def load_settings(
    *,
    profile: Optional[str] = None,
    base_dir: Optional[Path] = None,
    cli_sets: Optional[Sequence[str]] = None,
) -> AppSettings:
    cfg_dir = base_dir or Path(__file__).resolve().parent

    defaults = _read_yaml(cfg_dir / "defaults.yml")

    prof_name = profile or defaults.get("profile", "dev")
    prof_data = _read_yaml(cfg_dir / f"settings.{prof_name}.yml")

    local_data = _read_yaml(cfg_dir / "settings.local.yml")

    merged = _deep_merge(defaults, prof_data)
    merged = _deep_merge(merged, local_data)

    if cli_sets:
        merged = _deep_merge(merged, _dotset_to_dict(cli_sets))

    return AppSettings(**merged)
