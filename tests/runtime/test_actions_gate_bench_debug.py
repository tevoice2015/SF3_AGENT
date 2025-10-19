from __future__ import annotations

from sf3_agent.runtime.main_loop import _gate_allows_actions
from sf3_agent.runtime.settings.loader import load_settings


def test_any_assignment_gate_allows_actions_without_lock() -> None:
    settings = load_settings(profile="bench_debug")
    assert settings.identity.actions_gate == "any_assignment"

    assert _gate_allows_actions(
        settings.identity.actions_gate,
        has_assignments=True,
        locked=False,
        anchors_ready=False,
    )
    assert not _gate_allows_actions(
        settings.identity.actions_gate,
        has_assignments=False,
        locked=False,
        anchors_ready=False,
    )


def test_locked_gate_requires_lock_and_assignments() -> None:
    assert not _gate_allows_actions(
        "locked", has_assignments=True, locked=False, anchors_ready=True
    )
    assert _gate_allows_actions(
        "locked", has_assignments=True, locked=True, anchors_ready=False
    )


def test_anchors_ready_gate_requires_anchor_flag() -> None:
    assert not _gate_allows_actions(
        "anchors_ready", has_assignments=True, locked=False, anchors_ready=False
    )
    assert _gate_allows_actions(
        "anchors_ready", has_assignments=True, locked=False, anchors_ready=True
    )
