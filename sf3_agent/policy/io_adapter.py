from __future__ import annotations

from typing import (
    Any,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Protocol,
    runtime_checkable,
)

from sf3_agent.policy.actions import KEYS, resolve_action_sequence


@runtime_checkable
class PolicyInput(Protocol):
    """Minimal interface expected by policies."""

    def play_action(
        self,
        steps: Sequence[Tuple[Iterable[str], int]],
        overlap_frames: Optional[int] = None,
        inter_step_frames: Optional[int] = None,
        *,
        first_guard_frames: int = 0,
        align_before: bool = False,
        clamp_ms_min: Optional[int] = None,
    ) -> None: ...

    def press_sequence(
        self,
        seq: Sequence[Tuple[Iterable[str], int]],
        inter_step_ms: Optional[int] = None,
    ) -> None: ...

    def press_combo(
        self,
        keys: Iterable[str],
        hold_ms: int = 70,
        inter_step_ms: Optional[int] = None,
    ) -> None: ...

    def hold_block_low(self, facing_right: bool, ms: int = 200) -> None: ...

    def hold_block_high(self, facing_right: bool, ms: int = 200) -> None: ...

    def do_dash_fwd(self, facing_right: bool) -> None: ...

    def do_dash_back(self, facing_right: bool) -> None: ...

    def do_throw(
        self,
        facing_right: bool,
        back: bool = False,
        neutral: bool = False,
        hold_ms: Optional[int] = None,
    ) -> None: ...


class InputAdapter:
    """Thin façade over InputIO enabling dependency injection and offline stubs."""

    def __init__(self, backend: Optional[Any] = None) -> None:
        object.__setattr__(self, "_backend", backend)
        object.__setattr__(self, "_events", [])  # for optional offline capture
        object.__setattr__(
            self,
            "_cache",
            {
                "game_state": None,
                "observation": None,
                "metrics": {"by_cat": {}, "by_cat_rej": {}},
            },
        )

    # ------------------------------------------------------------------
    # Property helpers for shared state (game_state / observation / metrics)
    # ------------------------------------------------------------------
    @property
    def backend(self) -> Optional[Any]:
        return object.__getattribute__(self, "_backend")

    @property
    def game_state(self):
        backend = self.backend
        if backend is not None and hasattr(backend, "game_state"):
            return backend.game_state
        return object.__getattribute__(self, "_cache")["game_state"]

    @game_state.setter
    def game_state(self, value) -> None:
        backend = self.backend
        if backend is not None and hasattr(backend, "game_state"):
            backend.game_state = value
        object.__getattribute__(self, "_cache")["game_state"] = value

    @property
    def observation(self):
        backend = self.backend
        if backend is not None and hasattr(backend, "observation"):
            return backend.observation
        return object.__getattribute__(self, "_cache")["observation"]

    @observation.setter
    def observation(self, value) -> None:
        backend = self.backend
        if backend is not None and hasattr(backend, "observation"):
            backend.observation = value
        object.__getattribute__(self, "_cache")["observation"] = value

    @property
    def metrics(self):
        backend = self.backend
        if backend is not None and hasattr(backend, "metrics"):
            return backend.metrics
        return object.__getattribute__(self, "_cache")["metrics"]

    @metrics.setter
    def metrics(self, value) -> None:
        backend = self.backend
        if backend is not None:
            backend.metrics = value
        object.__getattribute__(self, "_cache")["metrics"] = value

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def play_action(
        self,
        steps: Sequence[Tuple[Iterable[str], int]],
        overlap_frames: Optional[int] = None,
        inter_step_frames: Optional[int] = None,
        *,
        first_guard_frames: int = 0,
        align_before: bool = False,
        clamp_ms_min: Optional[int] = None,
    ) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(
                (
                    "play_action",
                    list(steps),
                    {
                        "overlap_frames": overlap_frames,
                        "inter_step_frames": inter_step_frames,
                        "first_guard_frames": first_guard_frames,
                        "align_before": align_before,
                        "clamp_ms_min": clamp_ms_min,
                    },
                )
            )
            return
        backend.play_action(
            steps,
            overlap_frames=overlap_frames,
            inter_step_frames=inter_step_frames,
            first_guard_frames=first_guard_frames,
            align_before=align_before,
            clamp_ms_min=clamp_ms_min,
        )

    def press_sequence(
        self,
        seq: Sequence[Tuple[Iterable[str], int]],
        inter_step_ms: Optional[int] = None,
    ) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(
                ("press_sequence", list(seq), {"inter_step_ms": inter_step_ms})
            )
            return
        backend.press_sequence(seq, inter_step_ms=inter_step_ms)

    def press_combo(
        self,
        keys: Iterable[str],
        hold_ms: int = 70,
        inter_step_ms: Optional[int] = None,
    ) -> None:
        backend = self.backend
        keys_list = list(keys)
        if backend is None:
            self._events.append(
                (
                    "press_combo",
                    keys_list,
                    {"hold_ms": hold_ms, "inter_step_ms": inter_step_ms},
                )
            )
            return
        backend.press_combo(keys_list, hold_ms=hold_ms, inter_step_ms=inter_step_ms)

    def hold_block_low(self, facing_right: bool, ms: int = 200) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(("hold_block_low", facing_right, ms))
            return
        backend.hold_block_low(facing_right, ms=ms)

    def hold_block_high(self, facing_right: bool, ms: int = 200) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(("hold_block_high", facing_right, ms))
            return
        backend.hold_block_high(facing_right, ms=ms)

    def do_dash_fwd(self, facing_right: bool) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(("do_dash_fwd", facing_right))
            return
        backend.do_dash_fwd(facing_right)

    def do_dash_back(self, facing_right: bool) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(("do_dash_back", facing_right))
            return
        backend.do_dash_back(facing_right)

    def do_throw(
        self,
        facing_right: bool,
        back: bool = False,
        neutral: bool = False,
        hold_ms: Optional[int] = None,
    ) -> None:
        backend = self.backend
        if backend is None:
            self._events.append(("do_throw", facing_right, back, neutral, hold_ms))
            return
        backend.do_throw(facing_right, back=back, neutral=neutral, hold_ms=hold_ms)

    # ------------------------------------------------------------------
    # Convenience helpers used by action catalogs (tap/seq)
    # ------------------------------------------------------------------
    def tap(self, token: str, hold_ms: int = 60) -> None:
        keys = self._resolve_token(token)
        if not keys:
            return
        self.press_combo(keys, hold_ms=hold_ms, inter_step_ms=0)

    def seq(
        self,
        tokens: Sequence[str],
        hold_ms: int = 60,
        inter_step_ms: Optional[int] = None,
    ) -> None:
        steps: List[Tuple[List[str], int]] = []
        for token in tokens:
            keys = self._resolve_token(token)
            if keys:
                steps.append((keys, hold_ms))
        if not steps:
            return
        self.press_sequence(steps, inter_step_ms=inter_step_ms)

    def play_named(
        self, action: str, facing_right: bool, *, keys: Optional[dict[str, str]] = None
    ) -> None:
        """Convenience wrapper to resolve and play catalogued actions by name."""
        sequence = resolve_action_sequence(action, facing_right, keys=keys or KEYS)
        self.play_action(sequence)

    # ------------------------------------------------------------------
    # Event capture
    # ------------------------------------------------------------------
    @property
    def events(self) -> List[Any]:
        return list(object.__getattribute__(self, "_events"))

    def clear_events(self) -> None:
        object.__getattribute__(self, "_events").clear()

    # ------------------------------------------------------------------
    # Attribute forwarding
    # ------------------------------------------------------------------
    def __getattr__(self, item: str):
        backend = self.backend
        if backend is None:
            raise AttributeError(item)
        return getattr(backend, item)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_backend", "_events", "_cache"}:
            object.__setattr__(self, name, value)
            return
        backend = self.backend
        if backend is not None and hasattr(backend, name):
            setattr(backend, name, value)
        else:
            object.__setattr__(self, name, value)

    # ------------------------------------------------------------------
    # Internal token resolver (legacy catalog helpers)
    # ------------------------------------------------------------------
    def _resolve_token(self, token: str) -> List[str]:
        token = (token or "").upper()
        if "+" in token:
            keys: List[str] = []
            for part in token.split("+"):
                keys.extend(self._resolve_token(part))
            return keys

        aliases = {
            "P": "LP",
            "K": "LK",
            "MPUNCH": "MP",
            "HPUNCH": "HP",
            "MKICK": "MK",
            "HKICK": "HK",
        }
        token = aliases.get(token, token)

        diag = {
            "DOWNRIGHT": ("DOWN", "RIGHT"),
            "DOWNLEFT": ("DOWN", "LEFT"),
            "UPRIGHT": ("UP", "RIGHT"),
            "UPLEFT": ("UP", "LEFT"),
        }
        if token in diag:
            keys: List[str] = []
            for part in diag[token]:
                keys.extend(self._resolve_token(part))
            return keys

        key = KEYS.get(token)
        return [key] if isinstance(key, str) and key else []
