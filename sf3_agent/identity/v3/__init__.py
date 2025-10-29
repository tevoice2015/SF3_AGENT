from .tracker import IdentityTrackerV3
from .types import (
    IdentityV3Config,
    IdentityDecision as IdentityDecision,
    IdentityTrace as IdentityTrace,
)

__all__ = [
    "IdentityTrackerV3",
    "IdentityV3Config",
    "IdentityDecision",
    "IdentityTrace",
    "make_v3_backend",
]


def make_v3_backend(cfg: IdentityV3Config):
    """Devuelve el backend de identidad v3 (actualmente siempre IdentityTrackerV3)."""
    return IdentityTrackerV3(cfg)
