# common/metrics.py
import os
import io
import gzip
import json
import time
import shutil
import random
from typing import Optional, Iterable, Dict, Any, List


def _bool_env(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip() in ("1", "true", "yes", "on", "True", "TRUE")


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _split_env(name: str) -> Optional[List[str]]:
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    return [s.strip() for s in v.split(",") if s.strip()]


class MetricsManager:
    """
    JSONL logger con rotación y compresión opcional.

    ENV (valores por defecto entre []):
      SF3_METRICS_DIR           [metrics]     carpeta base
      SF3_METRICS_FILE          [metrics.jsonl] nombre de archivo (dentro del run_dir)
      SF3_METRICS_MAX_BYTES     [5242880]     5 MB por archivo antes de rotar
      SF3_METRICS_MAX_LINES     [0]           0 = deshabilitado (usar bytes); si >0, rota por líneas
      SF3_METRICS_COMPRESS      [1]           comprime .jsonl rotado a .jsonl.gz
      SF3_METRICS_LOG_EVERY_N   [15]          registrar 1 de cada N frames (throttle)
      SF3_METRICS_SAMPLE_PROB   [1.0]         probabilidad de log (muestreo Bernoulli)
      SF3_METRICS_INCLUDE_KEYS  []            lista coma-separada de claves a incluir
      SF3_METRICS_EXCLUDE_KEYS  []            lista coma-separada de claves a excluir
      SF3_METRICS_KEEP          [3]           cantidad de archivos rotados a conservar
    """

    def __init__(self, app: str = "sf3", run_id: Optional[str] = None):
        ts = time.strftime("%Y%m%d-%H%M%S")
        self.app = app
        self.run_id = run_id or ts

        base_dir = os.environ.get("SF3_METRICS_DIR", "metrics")
        os.makedirs(base_dir, exist_ok=True)
        self.run_dir = os.path.join(base_dir, f"{self.app}-{self.run_id}")
        os.makedirs(self.run_dir, exist_ok=True)

        self.filename = os.environ.get("SF3_METRICS_FILE", "metrics.jsonl")
        self.path = os.path.join(self.run_dir, self.filename)

        # Symlink/copia “latest” útil para tail rápido
        try:
            latest = os.path.join(base_dir, "metrics_latest.jsonl")
            if os.path.islink(latest) or os.path.exists(latest):
                try:
                    os.remove(latest)
                except Exception:
                    pass
            try:
                os.symlink(self.path, latest)
            except Exception:
                # en Windows sin privilegios de symlink: copia liviana
                shutil.copyfile(self.path, latest)
        except Exception:
            pass

        # --- defaults ajustados por pedido ---
        self.max_bytes = _int_env("SF3_METRICS_MAX_BYTES", 5 * 1024 * 1024)  # 5 MB
        self.max_lines = _int_env("SF3_METRICS_MAX_LINES", 0)  # 0 = off (usa bytes)
        self.compress = _bool_env("SF3_METRICS_COMPRESS", True)  # comprimir rotados
        self.keep = _int_env("SF3_METRICS_KEEP", 3)  # conservar 3 rotaciones

        self.log_every_n = _int_env("SF3_METRICS_LOG_EVERY_N", 15)
        self.sample_prob = _float_env("SF3_METRICS_SAMPLE_PROB", 1.0)

        self.include_keys = set(_split_env("SF3_METRICS_INCLUDE_KEYS") or [])
        self.exclude_keys = set(_split_env("SF3_METRICS_EXCLUDE_KEYS") or [])

        self._f = open(self.path, "a", encoding="utf-8")
        self._bytes = self._f.tell()
        self._lines = 0
        self._frame_idx = 0
        self._rot_seq = 0
        # --- HSG & event support ---
        self._last_relabel_ms = None  # type: Optional[float]
        self._counters = {
            "id_relabels": 0,
            "false_relabel_suspects": 0,
        }

    def _should_keep_key(self, k: str) -> bool:
        if self.include_keys:
            return k in self.include_keys
        if self.exclude_keys:
            return k not in self.exclude_keys
        return True

    def _filter_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # filtra 1er nivel; si necesitas nested filtering, amplía aquí
        return {k: v for k, v in payload.items() if self._should_keep_key(k)}

    def _maybe_rotate(self):
        need_rotate = False
        if self.max_lines > 0 and self._lines >= self.max_lines:
            need_rotate = True
        if self.max_bytes > 0 and self._bytes >= self.max_bytes:
            need_rotate = True
        if not need_rotate:
            return

        try:
            self._f.flush()
            self._f.close()
        except Exception:
            pass

        self._rot_seq += 1
        base = os.path.splitext(self.filename)[0]
        rot_name = f"{base}.{self._rot_seq:03d}.jsonl"
        rot_path = os.path.join(self.run_dir, rot_name)
        try:
            os.replace(self.path, rot_path)
        except Exception:
            # si no se puede replace (en Windows lock), intenta copy+truncate
            try:
                shutil.copyfile(self.path, rot_path)
                open(self.path, "w").close()
            except Exception:
                pass

        # compresión opcional
        if self.compress:
            gz_path = rot_path + ".gz"
            try:
                with open(rot_path, "rb") as fin, gzip.open(
                    gz_path, "wb", compresslevel=6
                ) as fout:
                    shutil.copyfileobj(fin, fout)
                os.remove(rot_path)
                rot_path = gz_path
            except Exception:
                pass

        # gc de antiguos
        try:
            files = sorted(
                [p for p in os.listdir(self.run_dir) if p.startswith(base + ".")],
                key=lambda s: os.path.getmtime(os.path.join(self.run_dir, s)),
            )
            if self.keep > 0 and len(files) > self.keep:
                for old in files[: -self.keep]:
                    try:
                        os.remove(os.path.join(self.run_dir, old))
                    except Exception:
                        pass
        except Exception:
            pass

        # reabrir nuevo
        self._f = open(self.path, "a", encoding="utf-8")
        self._bytes = self._f.tell()
        self._lines = 0

    def log_frame(self, telemetry: Dict[str, Any]):
        """Llamar desde el loop. Se respeta throttle y muestreo."""
        self._frame_idx += 1

        # throttle: 1 de cada N frames
        if self.log_every_n > 1 and (self._frame_idx % self.log_every_n) != 0:
            return

        # muestreo
        if self.sample_prob < 1.0 and random.random() > self.sample_prob:
            return

        try:
            payload = dict(telemetry or {})
            payload["ts"] = time.time()
            payload["frame_idx"] = self._frame_idx
            payload = self._filter_payload(payload)
            line = json.dumps(payload, ensure_ascii=False)
            self._f.write(line + "\n")
            self._bytes += len(line) + 1
            self._lines += 1
        except Exception:
            # no matar el loop por métricas
            pass

    def maybe_flush(self):
        try:
            self._f.flush()
        except Exception:
            pass
        self._maybe_rotate()

    def dump(self):
        """Llamar al finalizar."""
        try:
            self._f.flush()
            self._f.close()
        except Exception:
            pass


# ---- Event & HSG helpers (non-breaking additions) ----
def log_event(self, name: str, **kv):
    """
    Lightweight event logger that appends a JSON line with "event": name and extra fields.
    Also updates HSG-related counters:
      - "id.relabel" -> increments id_relabels and updates last_relabel_ms
      - "id.relabel.false" / "id.swap_false_positive" -> increments false_relabel_suspects
    """
    try:
        if name == "id.relabel":
            self._counters["id_relabels"] = self._counters.get("id_relabels", 0) + 1
            t_ms = kv.get("t_ms")
            if t_ms is None:
                import time as _t

                t_ms = _t.time() * 1000.0
            self._last_relabel_ms = float(t_ms)
        elif name in ("id.relabel.false", "id.swap_false_positive"):
            self._counters["false_relabel_suspects"] = (
                self._counters.get("false_relabel_suspects", 0) + 1
            )

        payload = dict(kv or {})
        payload["ts"] = time.time()
        payload["event"] = name
        payload = self._filter_payload(payload)
        line = json.dumps(payload, ensure_ascii=False)
        self._f.write(line + "\n")
        self._bytes += len(line) + 1
        self._lines += 1
    except Exception:
        pass


def get_counter(self, key: str) -> int:
    return int(self._counters.get(key, 0))


def time_since_last_relabel_ms(self, now_ms: float = None):
    if self._last_relabel_ms is None:
        return None
    if now_ms is None:
        now_ms = time.time() * 1000.0
    return float(now_ms) - float(self._last_relabel_ms)
