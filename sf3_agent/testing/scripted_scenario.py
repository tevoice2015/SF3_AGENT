from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Callable

from sf3_agent.policy.actions import resolve_action_sequence, KeyMap, KEYS
from sf3_agent.runtime.input_io import InputIO, FrameClock


@dataclass(frozen=True)
class ScriptedPhase:
    """High-level phase descriptor within the scripted match."""

    name: str
    start_frame: int
    duration: int
    actions: Dict[str, str]

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.duration


@dataclass(frozen=True)
class ScriptedAction:
    """Concrete action dispatched to a player at a specific frame."""

    frame: int
    player: str  # "P1" or "P2"
    action: str
    phase: str


@dataclass
class MatchScript:
    """Full scripted timeline for a character showcase (200 frames by default)."""

    character: str
    phases: List[ScriptedPhase] = field(default_factory=list)

    def timeline(self) -> List[ScriptedAction]:
        schedule: List[ScriptedAction] = []
        for phase in self.phases:
            for player, action in phase.actions.items():
                schedule.append(
                    ScriptedAction(
                        frame=phase.start_frame,
                        player=player,
                        action=action,
                        phase=phase.name,
                    )
                )
        schedule.sort(key=lambda evt: evt.frame)
        return schedule


SPECIAL_BY_CHARACTER: Dict[str, str] = {
    "alex": "ST_HP",
    "akuma": "QCF_MP",
    "chunli": "ST_HK",
    "dudley": "ST_MK",
    "elena": "CR_MK",
    "gill": "ST_HP",
    "gouki": "QCF_MP",
    "hugo": "ST_HP",
    "ibuki": "CR_MP",
    "ken": "DP_HP",
    "makoto": "ST_HP",
    "necro": "ST_MP",
    "oro": "ST_HP",
    "q": "ST_MP",
    "remy": "QCF_MP",
    "ryu": "QCF_MP",
    "sean": "QCF_MP",
    "twelve": "JF_MK",
    "urien": "ST_HK",
    "yang": "ST_MK",
    "yun": "JF_MP",
}


BASE_PHASES: Sequence[Dict[str, object]] = (
    {
        "name": "special_exchange",
        "duration": 20,
        "actions": {"P1": "SPECIAL", "P2": "BLOCK_LOW"},
    },
    {
        "name": "p1_dash_fwd",
        "duration": 10,
        "actions": {"P1": "DASH_FWD", "P2": "WALK_FWD"},
    },
    {
        "name": "p1_dash_fwd",
        "duration": 10,
        "actions": {"P1": "DASH_FWD", "P2": "WALK_FWD"},
    },
    {"name": "p1_UOH", "duration": 20, "actions": {"P1": "UOH", "P2": "BLOCK_LOW"}},
    {
        "name": "p1_throw_fwd",
        "duration": 20,
        "actions": {"P1": "THROW_FWD", "P2": "IDLE"},
    },
    {"name": "waiting", "duration": 20, "actions": {"P1": "IDLE", "P2": "IDLE"}},
    {"name": "poke_b", "duration": 20, "actions": {"P1": "BLOCK_LOW", "P2": "CR_HK"}},
    {"name": "poke_a", "duration": 20, "actions": {"P1": "DP_P", "P2": "BLOCK_HIGH"}},
    {
        "name": "air_game_a",
        "duration": 20,
        "actions": {"P1": "JF_FK", "P2": "DASH_FWD"},
    },
    {
        "name": "air_game_b",
        "duration": 20,
        "actions": {"P1": "DASH_FWD", "P2": "JB_HK"},
    },
    {"name": "poke_a", "duration": 40, "actions": {"P1": "DP_P", "P2": "JF_MK"}},
)
"""
BASE_PHASES: SequenceB[Dict[str, object]] = (
    {"name": "air_game_a", "duration": 20, "actions": {"P1": "JF_HK", "P2": "JF_HK"}},
    {
        "name": "air_game_b",
        "duration": 20,
        "actions": {"P1": "BLOCK_HIGH", "P2": "JF_LK"},
    },
    {"name": "close_range", "duration": 20, "actions": {"P1": "CR_LK", "P2": "CR_LK"}},
    {
        "name": "special_exchange",
        "duration": 20,
        "actions": {"P1": "SPECIAL", "P2": "BLOCK_LOW"},
    },
    {"name": "opening", "duration": 10, "actions": {"P1": "IDLE", "P2": "IDLE"}},
    {
        "name": "p1_dash_fwd",
        "duration": 10,
        "actions": {"P1": "DASH_FWD", "P2": "WALK_FWD"},
    },
    {"name": "p1_UOH", "duration": 20, "actions": {"P1": "UOH", "P2": "BLOCK_LOW"}},
    {
        "name": "p1_throw_fwd",
        "duration": 20,
        "actions": {"P1": "THROW_FWD", "P2": "IDLE"},
    },
    {"name": "poke_b", "duration": 20, "actions": {"P1": "BLOCK_LOW", "P2": "CR_HK"}},
    {"name": "poke_a", "duration": 20, "actions": {"P1": "DP_P", "P2": "BLOCK_HIGH"}},
    {
        "name": "air_game_a",
        "duration": 20,
        "actions": {"P1": "JF_HK", "P2": "DASH_BACK"},
    },
)

BASE_PHASES: SequenceC[Dict[str, object]] = (
    {"name": "special_exchange", "duration": 20, "actions": {"P1": "SPECIAL", "P2": "BLOCK_LOW"}},
    {"name": "opening", "duration": 10, "actions": {"P1": "IDLE", "P2": "IDLE"}},
    {"name": "special_exchange", "duration": 20, "actions": {"P1": "SPECIAL", "P2": "BLOCK_LOW"}},
    {"name": "opening", "duration": 10, "actions": {"P1": "IDLE", "P2": "IDLE"}},
)
"""


def normalise_name(name: str) -> str:
    return name.replace(" ", "").replace("-", "").lower()


class ScriptedScenarioBuilder:
    """Builds deterministic 200-frame scripts for each character."""

    def __init__(self, frame_budget: int = 200) -> None:
        self.frame_budget = frame_budget

    def build_for_character(self, character: str) -> MatchScript:
        special = SPECIAL_BY_CHARACTER.get(normalise_name(character), "ST_HP")
        phases: List[ScriptedPhase] = []
        frame_cursor = 0
        for spec in BASE_PHASES:
            name = spec["name"]  # type: ignore[index]
            duration = int(spec["duration"])  # type: ignore[index]
            if frame_cursor >= self.frame_budget:
                break
            if frame_cursor + duration > self.frame_budget:
                duration = max(1, self.frame_budget - frame_cursor)
            actions = dict(spec["actions"])  # type: ignore[index]
            actions = {
                player: (special if action == "SPECIAL" else action)
                for player, action in actions.items()
            }
            phases.append(
                ScriptedPhase(
                    name=name,
                    start_frame=frame_cursor,
                    duration=duration,
                    actions=actions,
                )
            )
            frame_cursor += duration
        return MatchScript(character=character, phases=phases)

    def build_rotation(self, characters: Iterable[str]) -> Dict[str, MatchScript]:
        return {char: self.build_for_character(char) for char in characters}


class DualScriptRunner:
    """Plays a scripted match using InputIO controllers (one per side)."""

    def __init__(
        self,
        controllers: Dict[str, InputIO],
        *,
        facing_right: Optional[Dict[str, bool]] = None,
        frame_clock: Optional[FrameClock] = None,
        keymaps: Optional[Dict[str, KeyMap]] = None,
        orientation_provider: Optional[Callable[[int, str], bool]] = None,
    ) -> None:
        self.controllers = controllers
        self.facing = facing_right or {"P1": True, "P2": False}
        self.frame_clock = frame_clock
        self.keymaps = keymaps or {}
        # Callback opcional: orientation_provider(frame_idx, player)->bool (facing_right)
        self.orientation_provider = orientation_provider

    def run(self, script: MatchScript) -> None:
        current_frame = 0
        for action in script.timeline():
            wait_frames = max(0, action.frame - current_frame)
            if self.frame_clock and wait_frames > 0:
                self.frame_clock.wait(wait_frames)
            current_frame = action.frame
            controller = self.controllers.get(action.player)
            if controller is None:
                continue
            if self.orientation_provider is not None:
                try:
                    facing_right = bool(
                        self.orientation_provider(action.frame, action.player)
                    )
                except Exception:
                    facing_right = self.facing.get(action.player, True)
            else:
                facing_right = self.facing.get(action.player, True)
            try:
                km = self.keymaps.get(action.player, KEYS)
                sequence = resolve_action_sequence(action.action, facing_right, keys=km)
            except KeyError:
                continue
            controller.play_action(sequence)


def build_full_character_rotation(frame_budget: int = 200) -> Dict[str, MatchScript]:
    builder = ScriptedScenarioBuilder(frame_budget=frame_budget)
    return builder.build_rotation(SPECIAL_BY_CHARACTER.keys())
