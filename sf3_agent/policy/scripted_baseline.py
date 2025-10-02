# policy/scripted_baseline.py
# Policies basadas en reglas fijas (scripted) para personajes,
# en particular un baseline de Ryu, con soporte de --iam (P1/P2) y
# mapeo a la telemetría del HUD (vida/meter/hit-confirm), usando SOLO SA1.

from __future__ import annotations
import math
import random
import time
from typing import Tuple, Optional, Mapping, Any

from sf3_agent.runtime.input_io import InputIO
from sf3_agent.policy.actions import resolve_action_sequence, compute_facing_right
from sf3_agent.runtime.game_state import GameState, HUDSnapshot


# --- v6-style facing: independent of P1/P2 ---
def compute_facing_right(self_cx: float, opp_cx: float) -> bool:
    return float(opp_cx) > float(self_cx)


# === Umbral para considerar que hay 1 stock de SA1 disponible (en % de barra) ===
# Ajusta a tu HUD si es necesario: 40–55 suele ir bien.
SA1_STOCK_THRESH = 85.0


class SimpleRyuPolicy:
    """
    Policy de Ryu basada en distancia y heurísticas simples (SOLO SA1):
    - Lejos: hadouken (QCF+P) o caminar; SA1 raw muy ocasional (castigar fireball/whiff).
    - Media: cr.MK xx hadouken, st.MP, UOH; chance de cr.MK xx SA1 si hay stock o confirm.
    - Jump-ins: selector (deep/mid/shallow) con confirm en aterrizaje.
    - Mixups: dash→throw / dash→low / dash→UOH (100–140 px) y kara-throw puntual.
    - Cerca: throw direccional / block bajo / parry alto / light confirm (cr.LK, cr.LK xx SA1) si hay stock/confirm.
    - Anti-air: si rival está encima y cerca → DP+HP, respaldo st.HK.
    """

    def __init__(
        self, io: InputIO, cooldown_ms: int = 90, i_am_p1: Optional[bool] = None
    ):
        self.io = io
        self.last_action_t = 0.0
        self.cooldown_ms = int(cooldown_ms)

        # Conocimiento del bando (CLI --iam). Si None, se infiere por votos laterales.
        self.i_am_p1: Optional[bool] = i_am_p1
        self._side_votes = 0  # >0 => izquierda (≈P1); <0 => derecha (≈P2)
        self._side_lock_after = 24  # nº de frames necesarios para fijar el voto

        # Cooldowns por categoría (alineado con métricas de v6)
        self._last_used = {k: 0.0 for k in ["super", "throw", "mixup", "AA", "chain"]}
        self.cooldowns = {
            "super": 3.5,
            "throw": 2.0,
            "mixup": 2.0,
            "AA": 0.7,
            "chain": 0.4,
        }

        # Diccionario para rechazos (debug)
        if getattr(self.io, "metrics", None) is not None:
            self.io.metrics.setdefault(
                "by_cat_rej", {k: 0 for k in self._last_used.keys()}
            )

    # ---------------- Utilidades internas ----------------
    def _ready(self) -> bool:
        """Verifica si ya pasó el cooldown global entre inputs."""
        jitter = random.uniform(-8.0, 8.0)  # ±8 ms
        return (time.time() - self.last_action_t) * 1000.0 >= (
            self.cooldown_ms + jitter
        )

    def _cd_ready(self, cat: str, now_s: float) -> bool:
        return (now_s - self._last_used.get(cat, 0.0)) >= self.cooldowns.get(cat, 0.0)

    def _cd_stamp(self, cat: str, now_s: float):
        self._last_used[cat] = now_s

    @staticmethod
    def dist(
        me: Tuple[float, float, float, float] | None,
        opp: Tuple[float, float, float, float] | None,
    ) -> float:
        if not me or not opp:
            return 1e9
        dx = opp[0] - me[0]
        dy = opp[1] - me[1]
        return math.hypot(dx, dy)

    @staticmethod
    def _choose_throw_back(
        me: Tuple[float, float, float, float],
        opp: Tuple[float, float, float, float],
        facing_right: bool,
    ) -> bool:
        me_x, opp_x = me[0], opp[0]
        if facing_right:
            return opp_x < me_x
        else:
            return opp_x > me_x

    def _mark_action(self):
        self.last_action_t = time.time()

    def _inc(self, cat: str):
        m = getattr(self.io, "metrics", None)
        if not m:
            return
        d = m.get("by_cat")
        if isinstance(d, dict) and cat in d:
            d[cat] += 1

    def _rej(self, cat: str):
        m = getattr(self.io, "metrics", None)
        if not m:
            return
        d = m.get("by_cat_rej")
        if isinstance(d, dict) and cat in d:
            d[cat] += 1

    # ---------- Telemetría (vida/meter/hit-confirm) ----------
    def _iam(self, me_x: float, opp_x: float) -> bool:
        """
        ¿Soy P1? Si no fue fijado por CLI, se infiere por posición (izquierda≈P1).
        """
        if self.i_am_p1 is not None:
            return self.i_am_p1
        # votar durante los primeros frames hasta fijar
        self._side_votes += 1 if me_x < opp_x else -1
        if abs(self._side_votes) >= self._side_lock_after:
            self.i_am_p1 = self._side_votes > 0
        # fallback mientras no se fije: asume izquierda=P1 si estoy más a la izq este frame
        return me_x < opp_x

    def _resolve_hud_and_map(
        self, state: object | None
    ) -> tuple[HUDSnapshot | None, Mapping[str, Any]]:
        if isinstance(state, GameState):
            return state.hud, state.telemetry
        gs = getattr(self.io, "game_state", None)
        if isinstance(gs, GameState):
            return gs.hud, gs.telemetry
        if isinstance(state, Mapping):
            return None, state
        return None, {}

    def _recent_hit_caused_by_me(
        self,
        i_am_p1: bool,
        hud: HUDSnapshot | None,
        telemetry: Mapping[str, Any],
    ) -> bool:
        if hud is not None:
            return bool(hud.recent_hit_on_p2 if i_am_p1 else hud.recent_hit_on_p1)
        return bool(
            telemetry.get("recent_hit_on_p2" if i_am_p1 else "recent_hit_on_p1", False)
        )

    def _my_meter_percent(
        self,
        i_am_p1: bool,
        hud: HUDSnapshot | None,
        telemetry: Mapping[str, Any],
    ) -> float:
        if hud is not None:
            value = hud.meter_p1 if i_am_p1 else hud.meter_p2
        else:
            value = telemetry.get("io_meter_p1" if i_am_p1 else "io_meter_p2", 0.0)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _have_sa1(
        self,
        i_am_p1: bool,
        hud: HUDSnapshot | None,
        telemetry: Mapping[str, Any],
    ) -> bool:
        if hud is not None:
            if hud.stock_ge1_p1 if i_am_p1 else hud.stock_ge1_p2:
                return True
            return self._my_meter_percent(i_am_p1, hud, telemetry) >= SA1_STOCK_THRESH
        flag = telemetry.get("sa_stock_ge1_p1" if i_am_p1 else "sa_stock_ge1_p2", None)
        if flag is True:
            return True
        return self._my_meter_percent(i_am_p1, hud, telemetry) >= SA1_STOCK_THRESH

    # ---------------- Política principal ----------------
    def step(
        self,
        me_cxcywh: Optional[Tuple[float, float, float, float]],
        opp_cxcywh: Optional[Tuple[float, float, float, float]],
        state: GameState | Mapping[str, Any] | None = None,
    ) -> None:
        if not me_cxcywh or not opp_cxcywh:
            return

        facing_right = compute_facing_right(me_cxcywh[0], opp_cxcywh[0])
        i_am_p1 = self._iam(me_cxcywh[0], opp_cxcywh[0])
        d = self.dist(me_cxcywh, opp_cxcywh)
        now_s = time.perf_counter()

        # Lecturas útiles
        hud, telemetry = self._resolve_hud_and_map(state)
        recent_hit_i_caused = self._recent_hit_caused_by_me(i_am_p1, hud, telemetry)

        # Umbrales de distancia
        FAR, MID = 150, 90

        # ---------- Anti-air ----------
        me_cy, opp_cy = me_cxcywh[1], opp_cxcywh[1]
        is_opp_above = (opp_cy + 8) < me_cy
        horiz_gap = abs(opp_cxcywh[0] - me_cxcywh[0])
        if is_opp_above and horiz_gap < 80 and self._ready():
            if self._cd_ready("AA", now_s):
                if random.random() < 0.8:
                    self.io.play_action(resolve_action_sequence("DP_HP", facing_right))
                else:
                    self.io.play_action(resolve_action_sequence("ST_HK", facing_right))
                self._inc("AA")
                self._cd_stamp("AA", now_s)
                self._mark_action()
                return
            else:
                self._rej("AA")

        # ---------- Jump-ins con confirm (MID..FAR) ----------
        if (MID <= d < FAR) and not is_opp_above and self._ready():
            # 15% de los ciclos intentará un jump-in; alterna profundidad/botón
            if random.random() < 0.15 and self._cd_ready("chain", now_s):
                depth = random.choice(["DEEP", "MID", "SHALLOW"])
                btn = "HK" if random.random() < 0.55 else "MK"

                # Confirm por defecto: ji → cr.MK xx hadouken.
                # Nota: la policy decide luego si gastar SA1 según hit/stock.
                confirm = "CHAIN_CR_MK_XX_HADOUKEN"
                confirm_delay = 30
                self.io.do_jump_in_confirm(
                    facing_right,
                    btn=btn,
                    depth=depth,
                    confirm_action=confirm,
                    confirm_delay_ms=confirm_delay,
                )
                self._inc("chain")
                self._cd_stamp("chain", now_s)
                self._mark_action()
                return
            elif not self._cd_ready("chain", now_s):
                self._rej("chain")

        # ---------- Lejos ----------
        if d >= FAR and self._ready():
            r = random.random()
            if (
                r < 0.15
                and self._cd_ready("super", now_s)
                and self._have_sa1(i_am_p1, hud, telemetry)
            ):
                # SA1 “raw” muy ocasional (para castigar fireball/whiff grande)
                self.io.play_action(resolve_action_sequence("RYU_SA1_P", facing_right))
                self._inc("super")
                self._cd_stamp("super", now_s)
            elif r < 0.70:
                self.io.play_action(
                    resolve_action_sequence("QCF_MP", facing_right)
                )  # hadouken medio
            else:
                self.io.play_action(resolve_action_sequence("WALK_FWD", facing_right))
            self._mark_action()
            return

        # ---------- Media distancia ----------
        if MID <= d < FAR and self._ready():
            r = random.random()
            # Confirm sin super: cr.MK xx hadouken
            if r < 0.30:
                if self._cd_ready("chain", now_s):
                    self.io.play_action(resolve_action_sequence("CR_MK", facing_right))
                    time.sleep(0.040)
                    self.io.play_action(resolve_action_sequence("QCF_MP", facing_right))
                    self._inc("chain")
                    self._cd_stamp("chain", now_s)
                else:
                    self._rej("super")
            elif r < 0.60:
                if self._cd_ready("chain", now_s):
                    self.io.play_action(resolve_action_sequence("CR_MK", facing_right))
                    time.sleep(0.040)
                    self.io.play_action(resolve_action_sequence("QCF_MP", facing_right))
                    self._inc("chain")
                    self._cd_stamp("chain", now_s)
                else:
                    self._rej("chain")
            elif r < 0.85:
                self.io.play_action(resolve_action_sequence("ST_MP", facing_right))
            else:
                if self._cd_ready("mixup", now_s):
                    self.io.do_uoh(hold_ms=60)
                    self._inc("mixup")
                    self._cd_stamp("mixup", now_s)
                else:
                    self._rej("mixup")
            self._mark_action()
            return

        # ---------- Cerca ----------
        # ---------- Cerca ----------
        if d < MID and self._ready():
            # Light confirm: cr.LK, cr.LK xx SA1
            if d < 75 and random.random() < 0.45 and self._cd_ready("super", now_s):
                self.io.do_chain_crlk_crlk_sa1(facing_right)
                self._inc("chain")
                self._inc("super")
                self._cd_stamp("super", now_s)
                self._mark_action()
                return

            r = random.random()
            if r < 0.20 and self._cd_ready("throw", now_s):
                # Kara-throw de Ryu (6MP~LP+LK)
                self.io.do_kara_throw_ryu(facing_right, tight=(random.random() < 0.5))
                self._inc("throw")
                self._cd_stamp("throw", now_s)
            elif r < 0.55 and self._cd_ready("throw", now_s):
                back = self._choose_throw_back(me_cxcywh, opp_cxcywh, facing_right)
                self.io.do_throw(facing_right, back=back, hold_ms=60)
                self._inc("throw")
                self._cd_stamp("throw", now_s)
            elif r < 0.80:
                self.io.hold_block_low(facing_right, ms=220)
            else:
                self.io.do_parry_high(facing_right, tap_ms=40)
            self._mark_action()
            return


class NullPolicy:
    """Policy que no hace nada; deja el control al tester por CLI."""

    def __init__(self, io, cooldown_ms=90, i_am_p1=True):
        self.io = io
        self.cooldown_ms = cooldown_ms
        self.i_am_p1 = i_am_p1

    def step(self, me, opp):
        # No-op total
        return


# -------- Factory --------
def get_policy(
    name: str, io: InputIO, cooldown_ms: int = 90, i_am_p1: Optional[bool] = None
):
    """
    name: "scripted" | "scripted_baseline"
    i_am_p1: si se pasa desde CLI (--iam == 'P1' -> True), se usa directamente.
             Si es None, la policy lo infiere por posición relativa.
    """
    name = (name or "").lower()
    if name in ("scripted", "scripted_baseline", "ryu", "ryu_scripted"):
        return SimpleRyuPolicy(io, cooldown_ms=cooldown_ms, i_am_p1=i_am_p1)
    # fallback
    return SimpleRyuPolicy(io, cooldown_ms=cooldown_ms, i_am_p1=i_am_p1)
