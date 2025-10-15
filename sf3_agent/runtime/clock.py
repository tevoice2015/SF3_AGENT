import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Clock:
    target_fps: int = 60

    def now_ms(self) -> int:
        return int(time.perf_counter() * 1000)

    def sleep_to_next_frame(self, start_ms: int) -> None:
        frame_ms = 1000.0 / float(self.target_fps)
        elapsed = self.now_ms() - start_ms
        remain = frame_ms - elapsed
        if remain > 0:
            time.sleep(remain / 1000.0)
