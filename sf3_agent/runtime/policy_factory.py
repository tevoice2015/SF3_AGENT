from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Optional, Type
import inspect

from sf3_agent.policy.defense_manager import DefenseManager
from sf3_agent.policy.backend import ScriptedPolicyBackend, MLPolicyBackend
from sf3_agent.policy.io_adapter import InputAdapter, PolicyInput
from sf3_agent.policy.scripted_baseline import NullPolicy
from sf3_agent.ports.policy import PolicyBackend
from sf3_agent.runtime.settings.schema import DefenseManagerCfg


@dataclass(frozen=True)
class PolicyConfigOverrides:
    kind: Optional[str] = None
    cooldown_ms: Optional[int] = None
    i_am_p1: Optional[bool] = None


def _resolve_int(value: Optional[int], fallback: int) -> int:
    if isinstance(value, int):
        return value
    return fallback


def _resolve_bool(value: Optional[bool], fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    return fallback


def _resolve_class(modnames: list[str], candidates: list[str]) -> Optional[Type]:
    for modname in modnames:
        try:
            mod = import_module(modname)
        except Exception:
            continue
        for clsname in candidates:
            cls = getattr(mod, clsname, None)
            if cls is not None:
                return cls
    return None


def _build_scripted_policy(
    kind: str,
    controller: InputAdapter,
    cooldown_ms: int,
    i_am_p1: bool,
    defense_manager: DefenseManager | None,
    defense_only: bool,
):
    name = (kind or "scripted").lower()

    if name in ("scripted", "scripted_baseline", "ryu", "ryu_scripted"):
        cls = _resolve_class(
            [
                "sf3_agent.policy.catalog.ryu.policy",
                "sf3_agent.policy.scripted_baseline",
                "sf3_agent.scripted_baseline",
            ],
            ["RyuScriptedPolicy", "ScriptedPolicy", "Policy"],
        )
        if cls is None:
            from sf3_agent.policy.simple_fighter import SimpleFighterPolicy

            return SimpleFighterPolicy(
                controller, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms
            )
        extra_kwargs = {}
        if defense_manager is not None:
            try:
                sig = inspect.signature(cls)
                if "defense_manager" in sig.parameters:
                    extra_kwargs["defense_manager"] = defense_manager
            except (TypeError, ValueError):
                pass
        if "defense_only" in inspect.signature(cls).parameters:
            extra_kwargs["defense_only"] = defense_only
        return cls(controller, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms, **extra_kwargs)

    if name in ("scripted_mod", "fighter"):
        from sf3_agent.policy.simple_fighter import SimpleFighterPolicy

        return SimpleFighterPolicy(controller, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms)

    raise ValueError(f"Unknown scripted policy kind: {kind}")


def build_policy_backend(
    *,
    base_kind: str,
    catalog_name: Optional[str],
    default_cooldown_ms: int,
    default_i_am_p1: bool,
    overrides: Optional[PolicyConfigOverrides] = None,
    io_backend: PolicyInput | InputAdapter | None = None,
    defense_cfg: DefenseManagerCfg | None = None,
) -> PolicyBackend:
    kind = (overrides.kind if overrides and overrides.kind else base_kind) or "scripted"
    cooldown_ms = _resolve_int(
        overrides.cooldown_ms if overrides else None, default_cooldown_ms
    )
    i_am_p1 = _resolve_bool(
        overrides.i_am_p1 if overrides else None,
        default_i_am_p1 if catalog_name != "P2" else False,
    )

    controller: InputAdapter
    if isinstance(io_backend, InputAdapter):
        controller = io_backend
    else:
        controller = InputAdapter(io_backend)

    defense_manager: DefenseManager | None = None
    defense_only = False
    if defense_cfg and defense_cfg.enabled:
        try:
            defense_manager = DefenseManager(defense_cfg)
            defense_only = bool(defense_cfg.defense_only)
        except Exception:
            defense_manager = None
            defense_only = False

    if kind == "ml":
        try:
            from sf3_agent.policy.ml_policy import MLPolicy

            policy = MLPolicy(
                controller,
                cooldown_ms=cooldown_ms,
                i_am_p1=i_am_p1,
            )
            return MLPolicyBackend(policy)
        except Exception:
            policy = NullPolicy(controller, cooldown_ms=cooldown_ms, i_am_p1=i_am_p1)
            return ScriptedPolicyBackend(policy)

    try:
        policy = _build_scripted_policy(
            kind,
            controller,
            cooldown_ms=cooldown_ms,
            i_am_p1=i_am_p1,
            defense_manager=defense_manager,
            defense_only=defense_only,
        )
    except Exception:
        policy = NullPolicy(controller, cooldown_ms=cooldown_ms, i_am_p1=i_am_p1)

    backend = ScriptedPolicyBackend(policy)
    return backend
