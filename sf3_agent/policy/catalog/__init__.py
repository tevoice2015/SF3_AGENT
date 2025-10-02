# policy/catalog/__init__.py
from typing import Dict, Callable, Any

# Registry de catálogos por personaje
_ACTIONS_REGISTRY: Dict[str, Dict[str, Callable[[Any], None]]] = {}


def register_actions(character: str, actions: Dict[str, Callable[[Any], None]]) -> None:
    """
    Registra un dict de acciones para un personaje.
    Cada acción es una función (io) -> None que ejecuta la secuencia de inputs.
    """
    _ACTIONS_REGISTRY[character.lower()] = dict(actions)


def get_actions(character: str) -> Dict[str, Callable[[Any], None]]:
    return _ACTIONS_REGISTRY.get(character.lower(), {})
