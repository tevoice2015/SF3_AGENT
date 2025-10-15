from sf3_agent.runtime.settings.schema import AppSettings


def test_video_fps_bounds():
    cfg = AppSettings()
    assert 30 <= cfg.video.fps_target <= 240
