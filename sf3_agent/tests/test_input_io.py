# tests/test_input_io.py
import pytest

from sf3_agent.runtime import input_io
from sf3_agent.runtime.game_state import (
    HUDSnapshot,
    IdentityRuntimeState,
    DetectionSnapshot,
    GameState,
)


class DummyBackend:
    def __init__(self):
        self.actions: list[tuple[str, str]] = []
        self.active = True
        self.ensure_calls = 0
        self.focus_calls = 0

    def ensure_ready(self) -> bool:
        self.ensure_calls += 1
        return self.active

    def focus(self) -> bool:
        self.focus_calls += 1
        return self.active

    def press(self, key: str) -> None:
        self.actions.append(("press", key))

    def release(self, key: str) -> None:
        self.actions.append(("release", key))


class TimeStub:
    def __init__(self):
        self.value = 0.0

    def perf_counter(self) -> float:
        return self.value

    def sleep(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture()
def io_env(monkeypatch):
    backend = DummyBackend()
    time_stub = TimeStub()
    monkeypatch.setattr(input_io, "time", time_stub)
    monkeypatch.setattr(input_io, "_sleep_ms", lambda ms: None)

    io = input_io.InputIO(backend=backend)
    return io, backend, time_stub


def make_game_state(*, hit_p2: bool) -> GameState:
    hud = HUDSnapshot(
        hp_p1=100.0,
        hp_p2=90.0,
        meter_p1=50.0,
        meter_p2=40.0,
        meter_raw_p1=50.0,
        meter_raw_p2=40.0,
        meter_presence_p1=(10, 2, 5),
        meter_presence_p2=(9, 2, 5),
        stock_ge1_p1=True,
        stock_ge1_p2=False,
        hp_drop_p1=0.0,
        hp_drop_p2=0.0,
        meter_gain_p1=0.0,
        meter_gain_p2=0.0,
        recent_hit_on_p1=False,
        recent_hit_on_p2=hit_p2,
    )
    tracking = IdentityRuntimeState(
        bbox_p1=None,
        bbox_p2=None,
        cxcywh_p1=None,
        cxcywh_p2=None,
        inited=True,
        ready=True,
        palette_locked=True,
        facing_right=True,
    )
    detection = DetectionSnapshot()
    return GameState(
        frame_index=1,
        timestamp=0.0,
        base_size=(384, 224),
        hud=hud,
        tracking=tracking,
        detections=detection,
    )


def test_press_one_respects_window(io_env):
    io, backend, _ = io_env
    backend.actions.clear()
    backend.active = True
    io._press_one("a")
    io._release_one("a")
    assert backend.actions == [("press", "a"), ("release", "a")]

    backend.actions.clear()
    backend.active = False
    io._press_one("b")
    assert backend.actions == []
    assert backend.ensure_calls >= 1


def test_is_target_active_uses_backend(io_env):
    io, backend, _ = io_env
    backend.active = False
    assert io._is_target_active() is False
    backend.active = True
    assert io._is_target_active() is True


def test_confirm_tick_uses_game_state(monkeypatch, io_env):
    io, _, time_stub = io_env
    io._hc_mark = None
    io.game_state = make_game_state(hit_p2=True)

    assert io.confirm_tick(i_am_p1=True, settle_ms=10) is False
    time_stub.value = 0.02
    assert io.confirm_tick(i_am_p1=True, settle_ms=10) is True

    io._hc_mark = None
    time_stub.value = 0.0
    io.game_state = make_game_state(hit_p2=False)
    assert io.confirm_tick(i_am_p1=True, settle_ms=10) is False
