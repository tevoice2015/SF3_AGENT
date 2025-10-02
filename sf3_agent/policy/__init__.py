# policy/__init__.py
from importlib import import_module

def _resolve_class(modnames, candidates):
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

def get_policy(name, io, cooldown_ms=90, i_am_p1=True):
    n = (name or "scripted").lower()

    if n == "scripted":
        cls = _resolve_class(
            ["sf3_agent.policy.scripted_baseline", "sf3_agent.scripted_baseline"],
            ["SimpleRyuPolicy", "ScriptedPolicy", "Policy"]
        )
        if cls is None:
            # solo si NO existe el baseline, usar modular
            from sf3_agent.policy.simple_fighter import SimpleFighterPolicy
            return SimpleFighterPolicy(io, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms)
        return cls(io, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms)

    if n in ("scripted_mod", "fighter"):
        from sf3_agent.policy.simple_fighter import SimpleFighterPolicy
        return SimpleFighterPolicy(io, i_am_p1=i_am_p1, cooldown_ms=cooldown_ms)

    if n == "ml":
        cls = _resolve_class(
            ["sf3_agent.policy.ml_policy", "sf3_agent.ml_policy"],
            ["MLPolicy"]
        )
        if cls is None:
            raise ImportError("No se encontró MLPolicy")
        return cls(io, i_am_p1=i_am_p1)

    raise ValueError(f"Unknown policy: {name}")