"""Policy action catalog utilities."""

from typing import Any, Callable, Dict

_ACTIONS_REGISTRY: Dict[str, Dict[str, Callable[[Any], None]]] = {}


def register_actions(character: str, actions: Dict[str, Callable[[Any], None]]) -> None:
    """Register an action mapping for a character."""
    _ACTIONS_REGISTRY[character.lower()] = dict(actions)


def get_actions(character: str) -> Dict[str, Callable[[Any], None]]:
    """Return the registered actions for a character, if any."""
    return _ACTIONS_REGISTRY.get(character.lower(), {})


try:
    from .ryu.policy import RyuScriptedPolicy  # noqa: F401
except Exception:  # pragma: no cover
    RyuScriptedPolicy = None  # type: ignore
