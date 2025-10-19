from sf3_agent.runtime.settings.loader import load_settings
from sf3_agent.runtime.di import build_all
from sf3_agent.policy.backend import ScriptedPolicyBackend
from sf3_agent.policy.scripted_baseline import NullPolicy


def test_di_builds_minimal():
    cfg = load_settings(profile="dev")
    components = build_all(cfg)
    assert "clock" in components
    assert "detector" in components
    assert "input" in components
    assert "policy_backend" in components
    backend = components["policy_backend"]
    assert isinstance(backend, ScriptedPolicyBackend)
    assert backend.policy is not None
    assert not isinstance(backend.policy, NullPolicy)
