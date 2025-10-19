from __future__ import annotations

from typing import Any

import numpy as np

from sf3_agent.runtime.settings.schema import (
    AppSettings,
    DetectorCfg,
    RendererCfg,
    TelemetryCfg,
    VideoCfg,
)
from sf3_agent.runtime import di


class DummyCapture:
    def __init__(self, window_substr: str | None = None) -> None:
        self.window_substr = window_substr

    def grab_client(self):
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        return frame, 4, 4


def test_build_all_smoke(monkeypatch):
    monkeypatch.setattr(di, "WindowCapture", DummyCapture)

    settings = AppSettings(
        detector=DetectorCfg(backend="mock"),
        renderer=RendererCfg(enabled=False),
        telemetry=TelemetryCfg(enabled=False),
        video=VideoCfg(target_window_title="dummy"),
    )

    components = di.build_all(settings)

    assert isinstance(components["capture"], DummyCapture)
    assert components["detector"] is not None
    assert components["tracker"] is not None
    assert components["input"]["backend"] == settings.input.backend

    hud_bundle: dict[str, Any] = components["hud"]
    assert callable(hud_bundle["compute"]["health"])
    assert callable(hud_bundle["compute"]["meter"])
    assert "config" in hud_bundle
