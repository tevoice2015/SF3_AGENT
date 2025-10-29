from __future__ import annotations

import pytest

from sf3_agent.policy.actions import (
    ACTIONS_V1,
    action_index,
    action_name,
    resolve_action_sequence,
)


def test_roundtrip_index_name():
    for idx, name in enumerate(ACTIONS_V1):
        assert action_index(name) == idx
        assert action_name(idx) == name


@pytest.mark.parametrize("facing_right", [True, False])
def test_all_actions_resolve(facing_right: bool):
    for name in ACTIONS_V1:
        seq = resolve_action_sequence(name, facing_right=facing_right)
        assert isinstance(seq, list)
        for step in seq:
            assert isinstance(step, tuple)
            keys, frames = step
            assert isinstance(keys, (list, tuple))
            assert all(isinstance(k, str) or k is None for k in keys)
            assert isinstance(frames, int)
            assert frames >= 0
