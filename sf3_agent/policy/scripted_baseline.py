# policy/scripted_baseline.py
# Punto de entrada para policies "scripted" del agente.

from __future__ import annotations

from typing import Optional

from sf3_agent.policy.catalog.ryu.policy import RyuScriptedPolicy
from sf3_agent.policy.context import PolicyContext
from sf3_agent.policy.io_adapter import PolicyInput

__all__ = ["RyuScriptedPolicy", "NullPolicy"]


class NullPolicy:
    """Policy que no hace nada; deja el control al tester por CLI."""

    def __init__(
        self, io: PolicyInput, cooldown_ms: int = 90, i_am_p1: bool = True
    ) -> None:
        self.io = io
        self.cooldown_ms = cooldown_ms
        self.i_am_p1 = i_am_p1

    def step(self, me, opp, context: Optional[PolicyContext] = None) -> None:
        # No-op total
        return
