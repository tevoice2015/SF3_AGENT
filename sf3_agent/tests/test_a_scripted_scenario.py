from sf3_agent.testing.scripted_scenario import (
    ScriptedScenarioBuilder,
    DualScriptRunner,
    build_full_character_rotation,
)


class StubInputIO:
    def __init__(self):
        self.played = []

    def play_action(self, steps):
        self.played.append(list(steps))


class StubClock:
    def __init__(self):
        self.wait_calls = []

    def wait(self, frames):
        self.wait_calls.append(frames)


def test_builder_generates_200_frame_script():
    builder = ScriptedScenarioBuilder(frame_budget=200)
    script = builder.build_for_character("Ryu")
    assert script.phases
    last_phase = script.phases[-1]
    assert last_phase.end_frame <= 200
    timeline = script.timeline()
    assert len(timeline) == len(script.phases) * 2  # two players per phase
    assert any(evt.action == "QCF_MP" for evt in timeline)


def test_dual_runner_dispatches_actions():
    builder = ScriptedScenarioBuilder(frame_budget=60)
    script = builder.build_for_character("Ken")
    p1 = StubInputIO()
    p2 = StubInputIO()
    clock = StubClock()
    runner = DualScriptRunner({"P1": p1, "P2": p2}, frame_clock=clock)
    runner.run(script)
    assert p1.played
    assert p2.played
    assert all(isinstance(frames, list) for frames in p1.played)
    assert any(wait > 0 for wait in clock.wait_calls)


def test_full_rotation_contains_all_characters():
    rotation = build_full_character_rotation()
    names = [name.lower() for name in rotation]
    assert "ryu" in names
    assert "yun" in names
    assert all(script.phases for script in rotation.values())
