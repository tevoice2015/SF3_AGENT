from __future__ import annotations

import time
from typing import Callable, Optional


class CommandRateLimiter:
    """Pequeño bucket para limitar eventos por segundo."""

    def __init__(
        self,
        rate_per_sec: int,
        *,
        time_fn: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._rate = max(0, int(rate_per_sec))
        self._time = time_fn or time.perf_counter
        self._sleep = sleep_fn or time.sleep
        self._interval = (1.0 / self._rate) if self._rate > 0 else 0.0
        self._next_slot = self._time()

    @property
    def enabled(self) -> bool:
        return self._rate > 0

    def acquire(self, amount: int = 1) -> None:
        if not self.enabled:
            return
        amount = max(1, int(amount))
        for _ in range(amount):
            now = self._time()
            delay = self._next_slot - now
            if delay > 0.0:
                self._sleep(delay)
                now = self._time()
            self._next_slot = max(self._next_slot, now) + self._interval

    def reset(self) -> None:
        self._next_slot = self._time()
