# runtime/input_io.py
# EnvÃ­a teclas al SO para ejecutar secuencias atÃ³micas con continuidad (hit-confirm friendly).
# Refactor: se eliminan completamente VK/SC/SendInput y estructuras ctypes.

from __future__ import annotations
import time
from typing import Iterable, Tuple, Sequence, Optional
from sf3_agent.policy.actions import resolve_action_sequence
from sf3_agent.ports.input_backend import InputBackend
from sf3_agent.runtime.input_backend import build_input_backend
from sf3_agent.runtime.rate_limiter import CommandRateLimiter

try:
    from sf3_agent.runtime.game_state import GameState
except Exception:  # pragma: no cover
    GameState = None


# ============================================================
# Config
# ============================================================
DEFAULT_INTERSTEP_MS = 20


# ============================================================
# Frame clock (~60 Hz) para alinear transiciones atÃ³micas
# ============================================================
class FrameClock:
    def __init__(self, fps: float = 59.94):
        self.set_fps(fps)

    def set_fps(self, fps: float):
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.ms_per_frame = 1000.0 / self.fps
        self._t = time.perf_counter()

    def wait(self, frames: int = 1):
        frames = max(1, int(frames))
        for _ in range(frames):
            self._t += self.dt
            delay = self._t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._t = time.perf_counter()


def _sleep_ms(ms: int):
    if ms > 0:
        time.sleep(ms / 1000.0)


# ============================================================
# Clase principal (pydirectinput Ãºnico)
# ============================================================
class InputIO:

    def _is_target_active(self):
        try:
            return bool(self._backend.ensure_ready())
        except Exception:
            return False

    def focus_window(self) -> bool:
        try:
            return bool(self._backend.focus())
        except Exception:
            return False

    def set_atomic_default(
        self, enabled: bool, overlap_frames: int = 1, inter_step_frames: int = 0
    ):
        self.atomic_default = bool(enabled)
        self.atomic_default_overlap = max(0, int(overlap_frames))
        self.atomic_default_gap = max(0, int(inter_step_frames))

    def set_rate_limit(self, cmds_per_sec: Optional[int]) -> None:
        """Actualiza el rate limiter dinámicamente."""
        if cmds_per_sec is None or int(cmds_per_sec) <= 0:
            self._rate_limiter = None
            return
        self._rate_limiter = CommandRateLimiter(int(cmds_per_sec))

    def __init__(
        self,
        default_inter_step_ms: int = DEFAULT_INTERSTEP_MS,
        window_keywords: Optional[Iterable[str]] = None,
        *,
        backend: Optional[InputBackend] = None,
        backend_kind: str = "win32",
        rate_limiter: Optional[CommandRateLimiter] = None,
        rate_limit_cmds_per_sec: Optional[int] = None,
    ):
        self.default_inter_step_ms = max(0, int(default_inter_step_ms))

        if backend is None:
            self._backend = build_input_backend(
                kind=backend_kind, window_keywords=window_keywords
            )
        else:
            self._backend = backend

        if rate_limiter is not None:
            self._rate_limiter = rate_limiter
        elif rate_limit_cmds_per_sec is not None:
            self._rate_limiter = CommandRateLimiter(rate_limit_cmds_per_sec)
        else:
            self._rate_limiter = None

        # Atomic defaults
        self.atomic_default = False
        self.atomic_default_overlap = 1
        self.atomic_default_gap = 0

        # MÃ©tricas opcionales
        self.metrics = getattr(self, "metrics", {"by_cat": {}, "by_cat_rej": {}})

        # Frame clock desactivado por defecto
        self.frame_clock: Optional[FrameClock] = None

        # Vars legadas (seguras)
        self._frame_dt_s = None
        self._last_frame_ts = None

    # ----------------- envío base -----------------
    def _acquire_rate_slot(self, amount: int = 1) -> None:
        limiter = getattr(self, "_rate_limiter", None)
        if limiter is not None:
            limiter.acquire(amount)

    def _press_one(self, name: str):
        if not self._is_target_active():
            return
        self._acquire_rate_slot()
        self._backend.press(name)

    def _release_one(self, name: str):
        if not self._is_target_active():
            return
        self._acquire_rate_slot()
        self._backend.release(name)

    # ----------------- API pública -----------------
    def press_combo(
        self, keys: Iterable[str], hold_ms: int = 70, inter_step_ms: int | None = None
    ):
        keys = list(dict.fromkeys(keys))
        for k in keys:
            self._press_one(k)
        _sleep_ms(hold_ms)
        for k in reversed(keys):
            self._release_one(k)
        _sleep_ms(
            self.default_inter_step_ms if inter_step_ms is None else inter_step_ms
        )

    def press_sequence(
        self, seq: Sequence[Tuple[Iterable[str], int]], inter_step_ms: int | None = None
    ):
        if not self._is_target_active():
            return
        if inter_step_ms is None:
            inter_step_ms = self.default_inter_step_ms
        for keys, ms in seq:
            keys = list(dict.fromkeys(keys))
            for k in keys:
                self._press_one(k)
            _sleep_ms(ms if ms > 0 else 1)
            for k in reversed(keys):
                self._release_one(k)
            _sleep_ms(inter_step_ms)

    # --------- Secuencia atÃ³mica (sin neutros) ----------
    def press_sequence_atomic(
        self,
        seq: Sequence[Tuple[Iterable[str], int]],
        overlap_frames: int = 1,
        inter_step_frames: int = 0,
        *,
        first_guard_frames: int = 1,
        align_before: bool = True,
    ):
        if not self._is_target_active():
            return
        steps = list(seq or [])
        if not steps:
            return

        clk = self.frame_clock
        ms_per_frame = clk.ms_per_frame if clk else 16.6667

        if align_before and clk:
            clk.wait(1)

        down: set[str] = set()

        for i, (keys, dur_ms) in enumerate(steps):
            cur = set(list(dict.fromkeys(keys)))
            nxt = (
                set(list(dict.fromkeys(steps[i + 1][0])))
                if i + 1 < len(steps)
                else set()
            )

            for k in cur - down:
                self._press_one(k)
                down.add(k)

            frames_total = max(1, int(round(float(max(1, dur_ms)) / ms_per_frame)))
            ovl = max(1, int(overlap_frames)) if i + 1 < len(steps) else 0

            guard = first_guard_frames if (i == 0 and i + 1 < len(steps)) else 0
            guard = min(guard, frames_total)
            hold = frames_total - guard - (ovl if i + 1 < len(steps) else 0)
            if hold < 0:
                hold = 0
                if i + 1 < len(steps):
                    ovl = max(0, frames_total - guard)

            if guard:
                if clk:
                    clk.wait(guard)
                else:
                    time.sleep(guard * ms_per_frame / 1000.0)
            if hold:
                if clk:
                    clk.wait(hold)
                else:
                    time.sleep(hold * ms_per_frame / 1000.0)

            if i + 1 < len(steps):
                for k in nxt - down:
                    self._press_one(k)
                    down.add(k)
                if ovl:
                    if clk:
                        clk.wait(ovl)
                    else:
                        time.sleep(ovl * ms_per_frame / 1000.0)
                for k in sorted(down - nxt, reverse=True):
                    self._release_one(k)
                    down.remove(k)
                if inter_step_frames:
                    if clk:
                        clk.wait(inter_step_frames)
                    else:
                        time.sleep(inter_step_frames * ms_per_frame / 1000.0)

        for k in sorted(list(down), reverse=True):
            self._release_one(k)
        down.clear()

    def play_action(
        self,
        steps: Sequence[Tuple[Iterable[str], int]],
        overlap_frames: int | None = None,
        inter_step_frames: int | None = None,
        first_guard_frames: int = 0,
        align_before: bool = False,
        clamp_ms_min: int | None = None,
    ):
        if not self._is_target_active():
            return
        steps = list(steps or [])
        if not steps:
            return

        if overlap_frames is None or inter_step_frames is None:
            if getattr(self, "atomic_default", False):
                if overlap_frames is None:
                    overlap_frames = int(getattr(self, "atomic_default_overlap", 1))
                if inter_step_frames is None:
                    inter_step_frames = int(getattr(self, "atomic_default_gap", 0))
        overlap_frames = int(
            max(0, overlap_frames if overlap_frames is not None else 0)
        )
        inter_step_frames = int(
            max(0, inter_step_frames if inter_step_frames is not None else 0)
        )
        clamp_ms_min = None if clamp_ms_min is None else int(max(0, clamp_ms_min))

        if clamp_ms_min is not None and steps:
            k0, ms0 = steps[0]
            if ms0 < clamp_ms_min:
                steps[0] = (k0, clamp_ms_min)

        if first_guard_frames and first_guard_frames > 1:
            first = steps[0]
            prefix = [first] * (int(first_guard_frames) - 1)
            steps = prefix + steps

        if self.frame_clock is not None:
            return self.press_sequence_atomic(
                steps,
                overlap_frames=overlap_frames,
                inter_step_frames=inter_step_frames,
                first_guard_frames=first_guard_frames,
                align_before=align_before,
            )
        return self.press_sequence(steps)

    # --------- Frame clock helpers ------------
    def enable_frame_clock(self, fps: float = 59.94):
        self.frame_clock = FrameClock(fps)

    def disable_frame_clock(self):
        self.frame_clock = None

    # --------- Helpers de direcciones / mapeos ------------
    def _dir_key(self, token: str, facing_right: bool) -> str:
        if token == "U":
            return "up"
        if token == "D":
            return "down"
        if token == "F":
            return "right" if facing_right else "left"
        if token == "B":
            return "left" if facing_right else "right"
        raise ValueError(f"DirecciÃ³n desconocida: {token}")

    def _dir_keys(self, token: str, facing_right: bool) -> list[str]:
        if token == "N":
            return []
        if token == "U":
            return ["up"]
        if token == "D":
            return ["down"]
        if facing_right:
            F, B = "right", "left"
        else:
            F, B = "left", "right"
        if token == "F":
            return [F]
        if token == "B":
            return [B]
        if token == "UF":
            return ["up", F]
        if token == "UB":
            return ["up", B]
        if token == "DF":
            return ["down", F]
        if token == "DB":
            return ["down", B]
        raise ValueError(f"DirecciÃ³n desconocida: {token}")

    # --------- Helpers bÃ¡sicos usados por policies ------------
    def hold_block_low(self, facing_right: bool, ms: int = 200):
        keys = self._dir_keys("DB", facing_right)
        self.press_combo(keys, hold_ms=ms, inter_step_ms=0)

    def hold_block_high(self, facing_right: bool, ms: int = 200):
        keys = self._dir_keys("B", facing_right)
        self.press_combo(keys, hold_ms=ms, inter_step_ms=0)

    def do_dash_fwd(self, facing_right: bool):
        self.play_action(resolve_action_sequence("DASH_FWD", facing_right))

    def do_dash_back(self, facing_right: bool):
        self.play_action(resolve_action_sequence("DASH_BACK", facing_right))

    def do_throw(
        self,
        facing_right: bool,
        back: bool = False,
        neutral: bool = False,
        hold_ms: Optional[int] = None,
    ):
        if hold_ms is None:
            key = "THROW_NEUT" if neutral else ("THROW_BACK" if back else "THROW_FWD")
            try:
                self.play_action(resolve_action_sequence(key, facing_right))
                return
            except KeyError:
                pass
        if neutral:
            self.press_combo(["a", "z"], hold_ms=hold_ms or 60, inter_step_ms=0)
        else:
            dir_key = self._dir_key("B" if back else "F", facing_right)
            self.press_combo(
                [dir_key, "a", "z"], hold_ms=hold_ms or 60, inter_step_ms=0
            )

    def do_parry_high(self, facing_right: bool, tap_ms: int = 40):
        try:
            if tap_ms is None or int(tap_ms) == 40:
                self.play_action(resolve_action_sequence("PARRY_HIGH", facing_right))
                m = getattr(self, "metrics", None)
                if isinstance(m, dict):
                    m.setdefault("by_cat", {}).setdefault("parry", 0)
                    m["by_cat"]["parry"] += 1
                return
        except KeyError:
            pass
        keys = self._dir_keys("F", facing_right)
        self.press_combo(keys, hold_ms=max(20, int(tap_ms)), inter_step_ms=0)
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m.setdefault("by_cat", {}).setdefault("parry", 0)
            m["by_cat"]["parry"] += 1

    def do_parry_low(self, facing_right: bool, tap_ms: int = 40):
        try:
            if tap_ms is None or int(tap_ms) == 40:
                self.play_action(resolve_action_sequence("PARRY_LOW", facing_right))
                m = getattr(self, "metrics", None)
                if isinstance(m, dict):
                    m.setdefault("by_cat", {}).setdefault("parry", 0)
                    m["by_cat"]["parry"] += 1
                return
        except KeyError:
            pass
        keys = self._dir_keys("D", facing_right)
        self.press_combo(keys, hold_ms=max(20, int(tap_ms)), inter_step_ms=0)
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m.setdefault("by_cat", {}).setdefault("parry", 0)
            m["by_cat"]["parry"] += 1

    # --------- Jump-ins / mixups / kara / SA3 helpers ------------
    def do_jump_in(self, facing_right: bool, btn: str = "HK", depth: str = "DEEP"):
        btnu = btn.upper()
        depthu = depth.upper()
        candidates = [f"JF_{btnu}_{depthu}", f"JF_{btnu}"]
        for key in candidates:
            try:
                self.play_action(resolve_action_sequence(key, facing_right))
                break
            except KeyError:
                continue
        else:
            raise KeyError(f"No alias de jump-in para {btn=} {depth=}.")

    def do_jump_in_confirm(
        self,
        facing_right: bool,
        btn: str = "HK",
        depth: str = "DEEP",
        confirm_action: str = "CHAIN_CR_MK_XX_HADOUKEN",
        airtime_ms: Optional[int] = None,
        confirm_delay_ms: int = 30,
    ):
        self.do_jump_in(facing_right, btn=btn, depth=depth)
        if airtime_ms is None:
            base = 380 if btn.upper() == "HK" else 350
            adj = {"DEEP": +20, "DEEP_PLUS": +40, "MID": -10, "SHALLOW": -30}.get(
                depth.upper(), 0
            )
            airtime_ms = max(260, base + adj)
        _sleep_ms(airtime_ms)
        _sleep_ms(confirm_delay_ms)
        self.play_action(resolve_action_sequence(confirm_action, facing_right))
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m.setdefault("by_cat", {}).setdefault("jumpin_confirm", 0)
            m["by_cat"]["jumpin_confirm"] += 1

    def do_uoh(self, hold_ms: int = 60):
        self.press_combo(["s", "x"], hold_ms=hold_ms)

    def do_mixup_dash_uoh(self, facing_right: bool):
        try:
            self.play_action(resolve_action_sequence("MIXUP_DASH_UOH", facing_right))
        except KeyError:
            self.do_dash_fwd(facing_right)
            self.do_uoh()

    def do_mixup_dash_block(
        self, facing_right: bool, low: bool = True, hold_ms: int = 120
    ):
        if low:
            for key in ("MIXUP_DASH_BLOCKLOW", "MIXUP_DASH_BLOCK"):
                try:
                    self.play_action(resolve_action_sequence(key, facing_right))
                    break
                except KeyError:
                    continue
            else:
                self.do_dash_fwd(facing_right)
                self.hold_block_low(facing_right, ms=hold_ms)
        else:
            self.do_dash_fwd(facing_right)
            self.hold_block_high(facing_right, ms=hold_ms)

    def do_kara_throw_ryu(self, facing_right: bool, tight: bool = False):
        key = "RYU_KARA_THROW_FWD_TIGHT" if tight else "RYU_KARA_THROW_FWD"
        self.play_action(resolve_action_sequence(key, facing_right))
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m.setdefault("by_cat", {}).setdefault("kara", 0)
            m["by_cat"]["kara"] += 1

    def do_sa3_hold_release(self, facing_right: bool, hold_ms: int = 1200):
        options = [400, 800, 1200]
        target = min(options, key=lambda x: abs(x - int(hold_ms)))
        key = f"RYU_SA3_HOLD_{target}"
        self.play_action(resolve_action_sequence(key, facing_right))
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            m.setdefault("by_cat", {}).setdefault("sa3_hold", 0)
            m["by_cat"]["sa3_hold"] += 1

    def do_mixup_dash_throw(self, facing_right: bool, back: bool = False):
        try:
            key = "MIXUP_DASH_THROW_BACK" if back else "MIXUP_DASH_THROW"
            self.play_action(resolve_action_sequence(key, facing_right))
        except KeyError:
            self.do_dash_fwd(facing_right)
            self.do_throw(facing_right, back=back)

    def do_mixup_dash_low(self, facing_right: bool):
        self.play_action(resolve_action_sequence("MIXUP_DASH_LOW", facing_right))

    def do_chain_crlk_crlk_sa1(self, facing_right: bool):
        self.play_action(resolve_action_sequence("CHAIN_CR_LK_LK_XX_SA1", facing_right))

    # --------- Confirmación no bloqueante ------------
    def confirm_tick(self, i_am_p1: bool, settle_ms: int = 20) -> bool:
        """Non-blocking confirm that uses the current GameState snapshot."""
        hud_recent = None
        gs = getattr(self, "game_state", None)
        hud = getattr(gs, "hud", None) if gs is not None else None
        if hud is not None:
            try:
                hud_recent = bool(
                    hud.recent_hit_on_p2 if i_am_p1 else hud.recent_hit_on_p1
                )
            except Exception:
                hud_recent = None
        if hud_recent is None and gs is not None:
            try:
                telem = getattr(gs, "telemetry", None)
                if isinstance(telem, dict):
                    key = "recent_hit_on_p2" if i_am_p1 else "recent_hit_on_p1"
                    hud_recent = bool(telem.get(key, False))
            except Exception:
                hud_recent = None
        if hud_recent is None:
            hud_recent = False
        now = time.perf_counter()

        if not hasattr(self, "_hc_mark"):
            self._hc_mark = None

        if hud_recent:
            if self._hc_mark is None:
                self._hc_mark = now
            elif (now - self._hc_mark) * 1000.0 >= max(0, int(settle_ms)):
                self._hc_mark = None
                return True
        else:
            self._hc_mark = None
        return False

    def metrics_super_attempt(self, name: str = "SA1"):
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            d = m.setdefault("super_stats", {}).setdefault(
                name, {"attempts": 0, "hits": 0}
            )
            d["attempts"] += 1

    def metrics_super_hit(self, name: str = "SA1"):
        m = getattr(self, "metrics", None)
        if isinstance(m, dict):
            d = m.setdefault("super_stats", {}).setdefault(
                name, {"attempts": 0, "hits": 0}
            )
            d["hits"] += 1

    def _super_stats(self):
        m = getattr(self, "metrics", None)
        if m is None or not isinstance(m, dict):
            self.metrics = m = {}
        return m.setdefault("super_stats", {})
