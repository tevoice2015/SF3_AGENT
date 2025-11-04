# policy/catalog/ryu/policy.py
# Scripted baseline policy for Ryu.

from __future__ import annotations
import math
import random
import time
from typing import Tuple, Optional, Mapping, Any
from types import MappingProxyType

from sf3_agent import dbg
from sf3_agent.policy.actions import resolve_action_sequence
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import PolicyInput
from sf3_agent.state import GameState, HUDSnapshot
from sf3_agent.policy.defense_manager import DefenseManager, DefenseDecision


# --- v6-style facing: independent of P1/P2 ---
def compute_facing_right(self_cx: float, opp_cx: float) -> bool:
    return float(opp_cx) > float(self_cx)


# === Umbral para considerar que hay 1 stock de SA1 disponible (en % de barra) ===
# Ajusta a tu HUD si es necesario: 40ÔÇô55 suele ir bien.
SA1_STOCK_THRESH = 85.0
PROJECTILE_DANGER_RANGE = 140.0
PROJECTILE_HEIGHT_TOLERANCE = 60.0
PROJECTILE_MIN_SPEED_PX_PER_FRAME = 0.45
PROJECTILE_MAX_REACTION_SEC = 0.32


class RyuScriptedPolicy:
    """
    Policy de Ryu basada en distancia y heur├¡sticas simples (SOLO SA1):
    - Lejos: hadouken (QCF+P) o caminar; SA1 raw muy ocasional (castigar fireball/whiff).
    - Media: cr.MK xx hadouken, st.MP, UOH; chance de cr.MK xx SA1 si hay stock o confirm.
    - Jump-ins: selector (deep/mid/shallow) con confirm en aterrizaje.
    - Mixups: dashÔåÆthrow / dashÔåÆlow / dashÔåÆUOH (100ÔÇô140 px) y kara-throw puntual.
    - Cerca: throw direccional / block bajo / parry alto / light confirm (cr.LK, cr.LK xx SA1) si hay stock/confirm.
    - Anti-air: si rival est├í encima y cerca ÔåÆ DP+HP, respaldo st.HK.
    """

    def __init__(
        self,
        io: PolicyInput,
        cooldown_ms: int = 90,
        i_am_p1: Optional[bool] = None,
        defense_manager: Optional[DefenseManager] = None,
        defense_only: bool = False,
    ):
        self.io = io
        self.last_action_t = 0.0
        self.cooldown_ms = int(cooldown_ms)
        self._defense_manager = defense_manager
        self._defense_only = bool(defense_only)
        self._defense_only_flagged: Optional[int] = None
        self._defense_debug_frame: Optional[int] = None
        self._pending_combo: Optional[dict[str, Any]] = None

        # Conocimiento del bando (CLI --iam). Si None, se infiere por votos laterales.
        self.i_am_p1: Optional[bool] = i_am_p1
        self._side_votes = 0  # >0 => izquierda (ÔëêP1); <0 => derecha (ÔëêP2)
        self._side_lock_after = 24  # n┬║ de frames necesarios para fijar el voto

        # Cooldowns por categor├¡a (alineado con m├®tricas de v6)
        self._last_used = {
            k: 0.0
            for k in [
                "super",
                "throw",
                "mixup",
                "AA",
                "chain",
                "parry",
                "block",
                "evade",
            ]
        }
        self.cooldowns = {
            "super": 3.5,
            "throw": 2.0,
            "mixup": 2.0,
            "AA": 0.7,
            "chain": 0.4,
            "parry": 0.16,
            "block": 0.18,
            "evade": 0.28,
        }

        # Diccionario para rechazos (debug)
        if getattr(self.io, "metrics", None) is not None:
            metrics = self.io.metrics
            by_cat = metrics.setdefault("by_cat", {})
            by_cat_rej = metrics.setdefault("by_cat_rej", {})
            for k in self._last_used.keys():
                by_cat.setdefault(k, 0)
                by_cat_rej.setdefault(k, 0)

    # ---------------- Utilidades internas ----------------
    def _ready(self) -> bool:
        """Verifica si ya pas├│ el cooldown global entre inputs."""
        jitter = random.uniform(-8.0, 8.0)  # ┬▒8 ms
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

    def _resolve_state(
        self, context: PolicyContext | GameState | Mapping[str, Any] | None
    ) -> Optional[GameState]:
        if isinstance(context, PolicyContext):
            return context.state
        if isinstance(context, GameState):
            return context
        gs = getattr(self.io, "game_state", None)
        if isinstance(gs, GameState):
            return gs
        return None

    @staticmethod
    def _defense_category(action: str) -> Optional[str]:
        if action.startswith("PARRY"):
            return "parry"
        if action.startswith("BLOCK"):
            return "block"
        if action in {"BACKDASH", "JUMP_BACK"}:
            return "evade"
        return None

    def _reject_defense(self, decision: DefenseDecision) -> None:
        cat = self._defense_category(decision.action)
        if cat:
            self._rej(cat)

    def _apply_defense_decision(
        self,
        decision: DefenseDecision,
        info: Mapping[str, Any] | None,
        facing_right: bool,
        now_s: float,
    ) -> bool:
        cat = self._defense_category(decision.action)
        if cat is None:
            return False
        info = info or {}
        if not self._cd_ready(cat, now_s):
            self._rej(cat)
            return False

        block_hold_ms = int(info.get("block_hold_ms") or 160)
        parry_tap_ms = int(info.get("parry_tap_ms") or 40)

        executed = False
        if decision.action == "BLOCK_LOW":
            self.io.hold_block_low(facing_right, ms=block_hold_ms)
            executed = True
        elif decision.action == "BLOCK_HIGH":
            self.io.hold_block_high(facing_right, ms=block_hold_ms)
            executed = True
        elif decision.action == "PARRY_LOW_TAP":
            self.io.do_parry_low(facing_right, tap_ms=parry_tap_ms)
            executed = True
        elif decision.action == "PARRY_HIGH_TAP":
            self.io.do_parry_high(facing_right, tap_ms=parry_tap_ms)
            executed = True
        elif decision.action == "BACKDASH":
            self.io.do_dash_back(facing_right)
            executed = True
        elif decision.action == "JUMP_BACK":
            self.io.play_action(resolve_action_sequence("JUMP_BACK", facing_right))
            executed = True
        else:
            return False

        if not executed:
            return False

        self._inc(cat)
        self._cd_stamp(cat, now_s)

        payload = {
            "action": decision.action,
            "reason": decision.reason,
            "lane": decision.lane,
            "mode": decision.mode,
            "dx_px": info.get("dx_px"),
            "use_velocity": info.get("use_velocity"),
            "tti_frames": info.get("tti_frames"),
            "taps_used": info.get("taps_used"),
            "corner": info.get("corner"),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        return True

    def _record_defense_info(
        self,
        state: Optional[GameState],
        info: Mapping[str, Any],
        decision: Optional[DefenseDecision],
    ) -> None:
        if state is None:
            if self._defense_debug_frame != -1:
                try:
                    dbg.cat("defense").every(1).log(
                        {
                            "frame": None,
                            "phase": "skip",
                            "reason": "state_missing",
                        }
                    )
                except Exception:
                    pass
                self._defense_debug_frame = -1
            return
        extras = state.extras
        extras_dict = dict(extras) if extras is not None else {}
        defense_section = extras_dict.get("defense")
        if isinstance(defense_section, Mapping):
            defense_section = dict(defense_section)
        else:
            defense_section = {}
        projectile_info = dict(info)
        if decision is not None:
            projectile_info.setdefault("chosen", decision.action)
            if decision.confidence is not None:
                projectile_info.setdefault("confidence", float(decision.confidence))
        projectile_info.setdefault("frame", int(state.frame_index))
        defense_section["projectile"] = projectile_info
        extras_dict["defense"] = defense_section
        object.__setattr__(state, "extras", MappingProxyType(extras_dict))
        object.__setattr__(state, "_telemetry_cache", None)
        log_payload = {
            "frame": int(state.frame_index),
            "reason": projectile_info.get("reason"),
            "action": projectile_info.get("chosen") or projectile_info.get("action"),
            "lane": projectile_info.get("lane"),
            "mode": projectile_info.get("mode"),
            "dx_px": projectile_info.get("dx_px"),
            "use_velocity": projectile_info.get("use_velocity"),
            "tti_frames": projectile_info.get("tti_frames"),
            "taps_used": projectile_info.get("taps_used"),
            "corner": projectile_info.get("corner"),
        }
        log_payload = {k: v for k, v in log_payload.items() if v is not None}
        if log_payload:
            try:
                dbg.cat("defense").every(1).log(log_payload)
            except Exception:
                pass
        self._defense_debug_frame = int(state.frame_index)

    # ---------- Telemetr├¡a (vida/meter/hit-confirm) ----------
    def _iam(self, me_x: float, opp_x: float) -> bool:
        """
        ┬┐Soy P1? Si no fue fijado por CLI, se infiere por posici├│n (izquierdaÔëêP1).
        """
        if self.i_am_p1 is not None:
            return self.i_am_p1
        # votar durante los primeros frames hasta fijar
        self._side_votes += 1 if me_x < opp_x else -1
        if abs(self._side_votes) >= self._side_lock_after:
            self.i_am_p1 = self._side_votes > 0
        # fallback mientras no se fije: asume izquierda=P1 si estoy m├ís a la izq este frame
        return me_x < opp_x

    def _resolve_hud_and_map(
        self, state: object | None
    ) -> tuple[HUDSnapshot | None, Mapping[str, Any]]:
        if isinstance(state, PolicyContext):
            return state.hud, state.telemetry
        if isinstance(state, GameState):
            return state.hud, state.telemetry
        gs = getattr(self.io, "game_state", None)
        if isinstance(gs, GameState):
            return gs.hud, gs.telemetry
        if isinstance(state, Mapping):
            return None, state
        return None, {}

    def _queue_combo(
        self,
        action_name: str,
        facing_right: bool,
        now_s: float,
        frame_index: Optional[int],
        *,
        category: str = "chain",
        timeout_s: float = 0.45,
    ) -> bool:
        if self._pending_combo is not None:
            return False
        try:
            sequence = resolve_action_sequence(action_name, facing_right)
        except KeyError:
            return False
        if not sequence:
            return False
        first_step, rest = sequence[0], sequence[1:]
        # Ejecuta el primer golpe y deja el resto pendiente hasta confirmar.
        self.io.play_action([first_step])
        if rest:
            self._pending_combo = {
                "steps": rest,
                "facing_right": facing_right,
                "timeout": now_s + timeout_s,
                "frame_idx": frame_index,
                "category": category,
                "start_time": now_s,
                "action": action_name,
                "fail_checks": 0,
            }
        else:
            if category:
                self._inc(category)
                self._cd_stamp(category, now_s)
            self._pending_combo = None
        self._mark_action()
        return True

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

    def _incoming_projectile(
        self,
        telemetry: Mapping[str, Any],
        me_cxcywh: Tuple[float, float, float, float],
        facing_right: bool,
    ) -> Optional[float]:
        projectiles = telemetry.get("projectiles") or ()
        if not projectiles:
            return None
        me_cx, me_cy = me_cxcywh[0], me_cxcywh[1]
        direction = 1.0 if facing_right else -1.0
        best_eta: Optional[float] = None
        for proj in projectiles:
            try:
                cx = float(proj.get("cx", 0.0))
                cy = float(proj.get("cy", 0.0))
                vx = float(proj.get("vx", 0.0))
            except (TypeError, ValueError):
                continue
            if abs(cy - me_cy) > PROJECTILE_HEIGHT_TOLERANCE:
                continue
            distance = direction * (cx - me_cx)
            if distance <= 0.0:
                continue
            speed = -direction * vx
            if speed < PROJECTILE_MIN_SPEED_PX_PER_FRAME:
                if distance > PROJECTILE_DANGER_RANGE:
                    continue
                speed = PROJECTILE_MIN_SPEED_PX_PER_FRAME
            eta_frames = distance / max(speed, 1e-6)
            if eta_frames < 0.0:
                continue
            eta_seconds = eta_frames / 60.0
            if eta_seconds > PROJECTILE_MAX_REACTION_SEC:
                continue
            if best_eta is None or eta_seconds < best_eta:
                best_eta = eta_seconds
        return best_eta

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

    # ---------------- Pol├¡tica principal ----------------
    def step(
        self,
        me_cxcywh: Optional[Tuple[float, float, float, float]],
        opp_cxcywh: Optional[Tuple[float, float, float, float]],
        context: PolicyContext | GameState | Mapping[str, Any] | None = None,
    ) -> None:
        if not me_cxcywh or not opp_cxcywh:
            return

        facing_right = compute_facing_right(me_cxcywh[0], opp_cxcywh[0])
        i_am_p1 = self._iam(me_cxcywh[0], opp_cxcywh[0])
        d = self.dist(me_cxcywh, opp_cxcywh)
        now_s = time.perf_counter()

        # Lecturas ├║tiles
        hud, telemetry = self._resolve_hud_and_map(context)
        state_obj = self._resolve_state(context)
        telemetry_map: Mapping[str, Any]
        if isinstance(telemetry, Mapping):
            telemetry_map = telemetry
        else:
            telemetry_map = {}
        if state_obj is not None and not telemetry_map:
            telemetry_map = state_obj.telemetry
        frame_for_debug: Optional[int] = None
        if state_obj is not None:
            frame_for_debug = int(state_obj.frame_index)
        else:
            frame_for_debug = (
                int(telemetry_map.get("frame_index"))
                if isinstance(telemetry_map, Mapping)
                and telemetry_map.get("frame_index") is not None
                else None
            )

        frame_index = frame_for_debug
        frame_index = frame_for_debug
        if self._pending_combo is not None:
            combo = self._pending_combo
            if combo.get("frame_idx") is None and frame_index is not None:
                combo["frame_idx"] = frame_index
            frame_origin = combo.get("frame_idx")
            same_frame = frame_index is not None and frame_origin == frame_index
            if same_frame:
                return
            hit_confirmed = self._recent_hit_caused_by_me(i_am_p1, hud, telemetry_map)
            if hit_confirmed:
                self.io.play_action(combo["steps"])
                category = combo.get("category")
                if category:
                    self._inc(category)
                    self._cd_stamp(category, now_s)
                self._pending_combo = None
                self._mark_action()
                return
            combo["fail_checks"] = combo.get("fail_checks", 0) + 1
            if now_s >= combo.get("timeout", now_s) or combo["fail_checks"] >= 2:
                self._pending_combo = None
                if self._ready():
                    self.io.hold_block_low(facing_right, ms=200)
                    self._mark_action()
                return
            self._pending_combo = combo
            return
            frame_for_debug = (
                int(telemetry_map.get("frame_index"))
                if isinstance(telemetry_map, Mapping)
                and telemetry_map.get("frame_index") is not None
                else None
            )

        # Umbrales de distancia
        FAR, MID = 150, 90

        if self._defense_manager is None:
            if (
                frame_for_debug is not None
                and self._defense_debug_frame != frame_for_debug
            ):
                try:
                    dbg.cat("defense").every(1).log(
                        {
                            "frame": frame_for_debug,
                            "phase": "skip",
                            "reason": "defense_manager_missing",
                        }
                    )
                except Exception:
                    pass
                self._defense_debug_frame = frame_for_debug
        if self._defense_manager is not None and state_obj is None:
            if (
                frame_for_debug is not None
                and self._defense_debug_frame != frame_for_debug
            ):
                try:
                    dbg.cat("defense").every(1).log(
                        {
                            "frame": frame_for_debug,
                            "phase": "skip",
                            "reason": "state_missing_for_manager",
                        }
                    )
                except Exception:
                    pass
                self._defense_debug_frame = (
                    frame_for_debug
                    if frame_for_debug is not None
                    else self._defense_debug_frame
                )

        if self._defense_manager is not None and state_obj is not None:
            decision, defense_info = self._defense_manager.try_projectile_defense(
                state_obj,
                telemetry_map,
                facing_right=facing_right,
                i_am_p1=i_am_p1,
            )
            if defense_info:
                self._record_defense_info(state_obj, defense_info, decision)
            if decision:
                if self._ready():
                    if self._apply_defense_decision(
                        decision, defense_info, facing_right, now_s
                    ):
                        self._mark_action()
                        return
                else:
                    self._reject_defense(decision)
        else:
            projectile_eta = self._incoming_projectile(
                telemetry_map, me_cxcywh, facing_right
            )
            if projectile_eta is not None:
                if self._ready():
                    if self._cd_ready("parry", now_s):
                        hold_ms = int(min(140, max(45, projectile_eta * 1000.0 * 1.2)))
                        self.io.do_parry_high(facing_right, tap_ms=hold_ms)
                        self._inc("parry")
                        self._cd_stamp("parry", now_s)
                        self._mark_action()
                        return
                    else:
                        self._rej("parry")
                else:
                    self._rej("parry")

        if self._defense_only:
            if (
                frame_for_debug is not None
                and self._defense_only_flagged != frame_for_debug
            ):
                try:
                    dbg.cat("defense").every(1).log(
                        {
                            "frame": frame_for_debug,
                            "reason": "defense_only_active",
                        }
                    )
                except Exception:
                    pass
                self._defense_only_flagged = frame_for_debug
            return

        # ---------- Anti-air ----------
        me_cy, opp_cy = me_cxcywh[1], opp_cxcywh[1]
        is_opp_above = (opp_cy + 8) < me_cy
        horiz_gap = abs(opp_cxcywh[0] - me_cxcywh[0])
        vertical_gap = me_cy - opp_cy
        if (
            is_opp_above
            and horiz_gap < 70
            and d < 130
            and vertical_gap > 20
            and self._ready()
        ):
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
            # 15% de los ciclos intentar├í un jump-in; alterna profundidad/bot├│n
            if random.random() < 0.15 and self._cd_ready("chain", now_s):
                btn = "HK" if random.random() < 0.55 else "MK"
                depth = random.choice(["DEEP", "MID", "SHALLOW"])

                # Confirm por defecto: ji → cr.MK xx hadouken.
                # Nota: la policy decide luego si gastar SA1 según hit/stock.
                confirm = "CHAIN_CR_MK_XX_HADOUKEN"
                confirm_delay = 30

                # Variante tardía: ji HK (deep+) → cr.HP xx QCB+HK (tatsu).
                if btn == "HK" and random.random() < 0.45:
                    depth = "DEEP_PLUS"
                    confirm = "CHAIN_CR_HP_XX_QCB_HK"
                    confirm_delay = 38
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
                # SA1 ÔÇ£rawÔÇØ muy ocasional (para castigar fireball/whiff grande)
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
            # Prioriza confirms seguros de normals cancelables
            if r < 0.25:
                if self._cd_ready("chain", now_s):
                    if self._queue_combo(
                        "CHAIN_CR_MK_XX_HADOUKEN",
                        facing_right,
                        now_s,
                        frame_for_debug,
                        category="chain",
                    ):
                        return
                else:
                    self._rej("chain")
            elif r < 0.45:
                if self._cd_ready("chain", now_s):
                    if self._queue_combo(
                        "CHAIN_CR_MK_XX_QCB_HK",
                        facing_right,
                        now_s,
                        frame_for_debug,
                        category="chain",
                    ):
                        return
                else:
                    self._rej("chain")
            elif r < 0.60:
                if self._cd_ready("chain", now_s):
                    if self._queue_combo(
                        "CHAIN_CR_MP_XX_HADOUKEN",
                        facing_right,
                        now_s,
                        frame_for_debug,
                        category="chain",
                    ):
                        return
                else:
                    self._rej("chain")
            elif r < 0.75:
                if self._cd_ready("chain", now_s):
                    if self._queue_combo(
                        "CHAIN_ST_MP_XX_HADOUKEN",
                        facing_right,
                        now_s,
                        frame_for_debug,
                        category="chain",
                    ):
                        return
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
            if r < 0.18 and self._cd_ready("throw", now_s):
                # Kara-throw de Ryu (6MP~LP+LK)
                self.io.do_kara_throw_ryu(facing_right, tight=(random.random() < 0.5))
                self._inc("throw")
                self._cd_stamp("throw", now_s)
            elif r < 0.36 and self._cd_ready("chain", now_s):
                if self._queue_combo(
                    "CHAIN_ST_LP_XX_DP_LP",
                    facing_right,
                    now_s,
                    frame_for_debug,
                    category="chain",
                    timeout_s=0.30,
                ):
                    return
                else:
                    self._rej("chain")
            elif r < 0.55 and self._cd_ready("throw", now_s):
                back = self._choose_throw_back(me_cxcywh, opp_cxcywh, facing_right)
                self.io.do_throw(facing_right, back=back, hold_ms=60)
                self._inc("throw")
                self._cd_stamp("throw", now_s)
            elif r < 0.72:
                if self._cd_ready("chain", now_s):
                    if self._queue_combo(
                        "CHAIN_ST_HP_XX_DP_HP",
                        facing_right,
                        now_s,
                        frame_for_debug,
                        category="chain",
                        timeout_s=0.35,
                    ):
                        return
                    else:
                        self._rej("chain")
                else:
                    self._rej("chain")
            else:
                if self._cd_ready("block", now_s):
                    self.io.hold_block_low(facing_right, ms=220)
                    self._inc("block")
                    self._cd_stamp("block", now_s)
                else:
                    self.io.do_parry_high(facing_right, tap_ms=40)
            self._mark_action()
            return
