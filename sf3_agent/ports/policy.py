from __future__ import annotations

from typing import Protocol, TYPE_CHECKING, Any

from sf3_agent.domain import ActionIntent

if TYPE_CHECKING:
    from sf3_agent.policy.context import PolicyContext


class PolicyBackend(Protocol):
    """Minimal contract for policies to decide actions."""

    def reset(self) -> None:
        """Reset policy state between rounds/episodes."""
        ...

    def decide(self, context: "PolicyContext") -> ActionIntent:
        """Compute the next action intent for the given context."""
        ...

    def attach_io(self, io: Any) -> None:
        """Optional hook to provide IO backend/adapter at runtime."""
        ...

    def get_controller(self) -> Any:
        """Return the controller/InputAdapter bound to the policy, if any."""
        ...
