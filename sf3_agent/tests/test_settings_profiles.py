from sf3_agent.runtime.settings.loader import load_settings


def test_profile_dev_loads_defaults():
    cfg = load_settings(profile="dev")
    assert cfg.profile == "dev"
    assert cfg.detector.backend in ("mock", "yolov8", "torch", "tensorrt")
