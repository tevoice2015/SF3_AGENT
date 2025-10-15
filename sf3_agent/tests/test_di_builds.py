from sf3_agent.runtime.settings.loader import load_settings
from sf3_agent.runtime.di import build_all


def test_di_builds_minimal():
    cfg = load_settings(profile="dev")
    components = build_all(cfg)
    assert "clock" in components
    assert "detector" in components
    assert "input" in components
