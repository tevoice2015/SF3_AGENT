from sf3_agent.runtime.settings.loader import load_settings


def test_cli_set_override_model_path():
    path = "D:/models/best.pt"
    cfg = load_settings(profile="bench", cli_sets=[f"detector.model_path={path}"])
    assert cfg.detector.model_path == path
