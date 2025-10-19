# policy/simple_fighter.py
from typing import Optional, Tuple, Mapping, Any
from sf3_agent.policy.base import BasePolicy
from sf3_agent.policy.context import PolicyContext
import os
from sf3_agent.policy.catalog import get_actions
from sf3_agent.state import GameState, HUDSnapshot
import sf3_agent.policy.catalog.ryu  # noqa: F401  # registra Ryu
import sf3_agent.policy.catalog.ken  # noqa: F401  # registra Ken
import sf3_agent.policy.catalog.chun  # noqa: F401  # registra Chun

BBoxLike = Optional[Tuple[float, float, float, float]]  # (cx, cy, w, h)


class SimpleFighterPolicy(BasePolicy):
    """
    Policy sencilla que usa el catálogo de acciones de Ryu.
    Heurísticas separadas para facilitar reuso:
      - _neutral(), _anti_air(), _confirm(), _fireball_game()
    """

    def __init__(self, io, i_am_p1: bool = True, cooldown_ms: int = 90):
        super().__init__(io, i_am_p1=i_am_p1)
        self.cooldown_ms = int(cooldown_ms)
        # Elegir personaje vía env var (default: ryu)
        self.char = os.environ.get("SF3_CHAR", "ryu").strip().lower()
        self.act = get_actions(self.char) or get_actions("ryu")
        self._last_ts = 0.0

    def _cooldown_ok(self) -> bool:
        import time

        t = time.time() * 1000.0
        if (t - self._last_ts) >= self.cooldown_ms:
            self._last_ts = t
            return True
        return False

    def _distance(self, me: BBoxLike, opp: BBoxLike) -> float:
        if not me or not opp:
            return 9999.0
        (mx, _, _, _), (ox, _, _, _) = me, opp
        return abs(mx - ox)

    def _neutral(self, me: BBoxLike, opp: BBoxLike) -> None:
        d = self._distance(me, opp)
        if d > 85:
            self.act.get("hadouken_p", lambda io: None)(self.io)
        elif d > 55:
            self.act.get("walk_fwd", lambda io: None)(self.io)
        else:
            self.act.get("jab", lambda io: None)(self.io)

    def _anti_air(self, me: BBoxLike, opp: BBoxLike) -> bool:
        if not me or not opp:
            return False
        _, my, _, _ = me
        _, oy, _, _ = opp
        if (my - oy) > 28:
            self.act.get("shoryuken_p", lambda io: None)(self.io)
            return True
        return False

    def _resolve_state_sources(
        self, context_or_state: Optional[object]
    ) -> Tuple[Optional[HUDSnapshot], Mapping[str, Any]]:
        if isinstance(context_or_state, PolicyContext):
            return context_or_state.hud, context_or_state.telemetry
        if isinstance(context_or_state, GameState):
            return context_or_state.hud, context_or_state.telemetry
        gs = getattr(self.io, "game_state", None)
        if isinstance(gs, GameState):
            return gs.hud, gs.telemetry
        if isinstance(context_or_state, Mapping):
            return None, context_or_state
        return None, {}

    def _confirm(
        self,
        me: BBoxLike,
        opp: BBoxLike,
        hud: Optional[HUDSnapshot],
        telemetry: Mapping[str, Any],
    ) -> bool:
        if hud is not None:
            hit = hud.recent_hit_on_p2 if self.i_am_p1 else hud.recent_hit_on_p1
        else:
            hit = telemetry.get(
                "recent_hit_on_p2" if self.i_am_p1 else "recent_hit_on_p1", False
            )
        if bool(hit):
            self.act.get("super_art1", lambda io: None)(self.io)
            return True
        return False

    def _fireball_game(
        self,
        me: BBoxLike,
        opp: BBoxLike,
        hud: Optional[HUDSnapshot],
        telemetry: Mapping[str, Any],
    ) -> bool:
        if hud is not None:
            meter_pct = hud.meter_p1 if self.i_am_p1 else hud.meter_p2
        else:
            meter_pct = telemetry.get(
                "io_meter_p1" if self.i_am_p1 else "io_meter_p2", 0.0
            )
        try:
            meter_pct = float(meter_pct)
        except (TypeError, ValueError):
            meter_pct = 0.0
        if meter_pct > 40.0:
            self.act.get("hadouken_p", lambda io: None)(self.io)
            return True
        return False

    def step(
        self,
        me: BBoxLike,
        opp: BBoxLike,
        context: Optional[PolicyContext] = None,
    ) -> None:
        if not self._cooldown_ok():
            return
        hud, telemetry = self._resolve_state_sources(context)
        if self._anti_air(me, opp):
            return
        if self._confirm(me, opp, hud, telemetry):
            return
        if self._fireball_game(me, opp, hud, telemetry):
            return
        self._neutral(me, opp)
