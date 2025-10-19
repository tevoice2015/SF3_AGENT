from sf3_agent.runtime.policy_factory import (
    build_policy_backend,
    PolicyConfigOverrides,
)
from sf3_agent.policy.io_adapter import InputAdapter
from sf3_agent.policy.backend import ScriptedPolicyBackend, MLPolicyBackend


class DummyIO:
    def __init__(self):
        self.game_state = None
        self.observation = None


def test_build_policy_backend_uses_io_adapter():
    backend = build_policy_backend(
        base_kind="scripted",
        catalog_name="P1",
        default_cooldown_ms=90,
        default_i_am_p1=True,
        overrides=None,
        io_backend=None,
    )
    controller = backend.get_controller()
    assert isinstance(controller, InputAdapter)
    assert controller.backend is None
    assert isinstance(backend, ScriptedPolicyBackend)


def test_build_policy_backend_applies_overrides_and_io():
    io_backend = DummyIO()
    backend = build_policy_backend(
        base_kind="scripted",
        catalog_name="P2",
        default_cooldown_ms=90,
        default_i_am_p1=False,
        overrides=PolicyConfigOverrides(
            kind="scripted", cooldown_ms=120, i_am_p1=False
        ),
        io_backend=io_backend,
    )
    controller = backend.get_controller()
    assert isinstance(controller, InputAdapter)
    assert controller.backend is io_backend
    assert isinstance(backend, ScriptedPolicyBackend)


def test_build_policy_backend_selects_ml_backend():
    backend = build_policy_backend(
        base_kind="ml",
        catalog_name="P1",
        default_cooldown_ms=120,
        default_i_am_p1=True,
        overrides=PolicyConfigOverrides(kind="ml", cooldown_ms=150, i_am_p1=True),
        io_backend=None,
    )
    assert isinstance(backend, MLPolicyBackend)
    controller = backend.get_controller()
    assert isinstance(controller, InputAdapter)
