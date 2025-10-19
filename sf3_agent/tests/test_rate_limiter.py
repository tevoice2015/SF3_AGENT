from sf3_agent.runtime.rate_limiter import CommandRateLimiter


class TimeStub:
    def __init__(self, start: float = 0.0):
        self.value = float(start)

    def __call__(self) -> float:
        return self.value

    def advance(self, delta: float) -> None:
        self.value += float(delta)


class SleepStub:
    def __init__(self, clock: TimeStub):
        self.clock = clock
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)
        self.clock.advance(seconds)


def test_acquire_respects_rate_spacing():
    clock = TimeStub()
    sleeper = SleepStub(clock)
    limiter = CommandRateLimiter(10, time_fn=clock, sleep_fn=sleeper)

    limiter.acquire()
    assert sleeper.calls == []

    limiter.acquire()
    limiter.acquire()

    assert sleeper.calls == [0.1, 0.1]
    assert abs(clock() - 0.2) < 1e-9


def test_acquire_with_amount_batches_multiple_slots():
    clock = TimeStub()
    sleeper = SleepStub(clock)
    limiter = CommandRateLimiter(5, time_fn=clock, sleep_fn=sleeper)  # 0.2 s

    limiter.acquire(amount=3)

    # Primera iteración sin sleep, las restantes dos respetan el intervalo.
    assert sleeper.calls == [0.2, 0.2]
    assert abs(clock() - 0.4) < 1e-9


def test_reset_aligns_with_current_time():
    clock = TimeStub()
    sleeper = SleepStub(clock)
    limiter = CommandRateLimiter(4, time_fn=clock, sleep_fn=sleeper)

    limiter.acquire()
    clock.advance(1.0)
    limiter.reset()
    limiter.acquire()

    # Tras reset no debería dormir porque _next_slot se alinea con el tiempo actual.
    assert sleeper.calls == []


def test_disabled_rate_skips_sleep():
    clock = TimeStub()
    sleeper = SleepStub(clock)
    limiter = CommandRateLimiter(0, time_fn=clock, sleep_fn=sleeper)

    for _ in range(5):
        limiter.acquire()

    assert sleeper.calls == []
    assert clock() == 0.0
