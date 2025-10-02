# common/render.py
"""
common.render
=============

Lightweight rendering abstractions for SF3 bot:
- NullRenderer: zero-cost no-op for --play (no cv2 import, no threads).
- OpenCVRenderer: non-blocking debug window ("Bot Vision") for --debug.
- create_renderer(): factory that returns the appropriate backend.

Design goals
------------
- Zero overhead in --play (no window, no threads, no queue work).
- Robust in --debug: imshow + waitKey(1) in the SAME thread; watchdog to
  recover from HighGUI stalls; drop-oldest queue to avoid producer blocking.
- Lazy import of cv2 to keep import-time cost negligible if unused.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import time
import threading
import queue
import logging

__all__ = [
    "Renderer",
    "NullRenderer",
    "OpenCVRenderer",
    "create_renderer",
    "RenderConfig",
]

logger = logging.getLogger(__name__)
if not logger.handlers:
    # Leave logging configuration to the application;
    # attach a NullHandler to avoid "No handler" warnings by default.
    logger.addHandler(logging.NullHandler())


class Renderer(ABC):
    """Minimal interface for debug rendering backends."""

    @abstractmethod
    def start(self) -> None:
        """Start background resources (threads, windows)."""
        raise NotImplementedError

    @abstractmethod
    def submit(self, frame_bgr) -> None:  # type: ignore[no-untyped-def]
        """Submit a BGR frame (numpy array) to render. Must never block.
        In no-op implementations, this should do nothing.
        """
        raise NotImplementedError

    @abstractmethod
    def stop(self) -> None:
        """Stop background resources and close windows gracefully."""
        raise NotImplementedError


class NullRenderer(Renderer):
    """Zero-cost renderer used in --play or when debug UI is off.
    - No cv2 imports, no threads, no queue allocations.
    - All methods are O(1) no-ops.
    """

    __slots__ = ()

    def start(self) -> None:  # pragma: no cover - trivial no-op
        return

    def submit(self, frame_bgr) -> None:  # pragma: no cover - trivial no-op
        return

    def stop(self) -> None:  # pragma: no cover - trivial no-op
        return


class DropOldestQueue(queue.Queue):
    """A small queue (default size=2) that drops the oldest item instead of
    blocking when full. Prevents producer backpressure and GUI deadlocks.
    """

    __slots__ = ()

    def __init__(self, maxsize: int = 2) -> None:
        super().__init__(maxsize=maxsize)

    def put_drop_oldest(self, item) -> None:  # type: ignore[no-untyped-def]
        try:
            self.put_nowait(item)
        except queue.Full:
            try:
                _ = self.get_nowait()  # discard oldest
            except queue.Empty:
                pass
            self.put_nowait(item)


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for renderers."""

    backend: str = "opencv"  # "opencv" or "off"
    window_name: str = "BotVision"
    target_fps: int = 30
    queue_size: int = 2
    recreate_gap_sec: float = 2.0  # watchdog threshold for re-creating window
    resize_width: int = 768  # 0 = no resize
    resize_height: int = 448


class OpenCVRenderer(Renderer):
    """Non-blocking renderer using OpenCV HighGUI, intended for --debug only.

    Notes
    -----
    - Creates and manages the window in the SAME thread that calls waitKey(1).
    - Uses a watchdog thread to re-create the window if frames stop arriving,
      which mitigates certain HighGUI freeze states on Windows.
    - Producer never blocks: frames are queued with drop-oldest policy.
    - All threads are daemonic to avoid shutdown hangs.
    """

    def __init__(self, cfg: Optional[RenderConfig] = None) -> None:
        self.cfg = cfg or RenderConfig()
        # Lazy import to keep --play startup cost minimal
        import cv2  # type: ignore

        self.cv2 = cv2
        self._q: DropOldestQueue = DropOldestQueue(maxsize=self.cfg.queue_size)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_ts = time.time()
        self._started = False

    # --- Public API ---

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop.clear()
        t_render = threading.Thread(
            target=self._render_loop, name="BotVisionRender", daemon=True
        )
        t_watch = threading.Thread(
            target=self._watchdog_loop, name="BotVisionWatchdog", daemon=True
        )
        t_render.start()
        t_watch.start()
        self._threads = [t_render, t_watch]
        logger.debug("OpenCVRenderer started with config: %s", self.cfg)

    def submit(self, frame_bgr) -> None:  # type: ignore[no-untyped-def]
        if not self._started or self._stop.is_set():
            return
        self._last_ts = time.time()
        # Never block the producer. If the queue is full, drop the oldest.
        self._q.put_drop_oldest(frame_bgr)

    def stop(self) -> None:
        if not self._started:
            return
        self._stop.set()
        # Do not join daemon threads to avoid slow shutdowns.
        try:
            self.cv2.destroyAllWindows()
        except Exception as exc:  # pragma: no cover - platform dependent
            logger.debug("destroyAllWindows() failed: %s", exc)
        self._started = False
        logger.debug("OpenCVRenderer stopped.")

    # --- Internal loops ---

    def _render_loop(self) -> None:
        """Owns the window and processes GUI events; single thread is key."""
        try:
            self.cv2.namedWindow(self.cfg.window_name, self.cv2.WINDOW_NORMAL)
            if self.cfg.resize_width > 0 and self.cfg.resize_height > 0:
                self.cv2.resizeWindow(
                    self.cfg.window_name, self.cfg.resize_width, self.cfg.resize_height
                )
        except Exception as exc:  # pragma: no cover - GUI dependent
            logger.warning("Failed to create window: %s", exc)

        period = 1.0 / self.cfg.target_fps if self.cfg.target_fps > 0 else 0.0

        while not self._stop.is_set():
            tick = time.perf_counter()

            try:
                frame = self._q.get_nowait()
            except queue.Empty:
                frame = None

            if frame is not None:
                try:
                    self.cv2.imshow(self.cfg.window_name, frame)
                except Exception as exc:  # pragma: no cover
                    logger.debug("imshow failed: %s", exc)

            # Always process window events in this same thread.
            try:
                _ = self.cv2.waitKey(1) & 0xFF
            except Exception as exc:  # pragma: no cover
                logger.debug("waitKey failed: %s", exc)

            if period:
                remain = period - (time.perf_counter() - tick)
                if remain > 0:
                    # Small sleep to yield CPU without harming responsiveness
                    time.sleep(min(remain, 0.005))

        # Tear down window on exit
        try:
            self.cv2.destroyWindow(self.cfg.window_name)
        except Exception:
            pass

    def _watchdog_loop(self) -> None:
        gap = self.cfg.recreate_gap_sec
        # Re-create window if no frames arrived recently (helps HighGUI stalls)
        while not self._stop.is_set():
            time.sleep(1.0)
            if time.time() - self._last_ts > gap:
                logger.warning(
                    "GUI freeze suspected: no new frame for > %.1fs. Recreating window.",
                    gap,
                )
                try:
                    self.cv2.destroyAllWindows()
                    self.cv2.namedWindow(self.cfg.window_name, self.cv2.WINDOW_NORMAL)
                    if self.cfg.resize_width > 0 and self.cfg.resize_height > 0:
                        self.cv2.resizeWindow(
                            self.cfg.window_name,
                            self.cfg.resize_width,
                            self.cfg.resize_height,
                        )
                    self._last_ts = time.time()
                except Exception as exc:  # pragma: no cover
                    logger.debug("Window recreation failed: %s", exc)


# ---- Factory ----


def create_renderer(
    mode_debug: bool,
    backend: str = "opencv",
    fps: int = 30,
    window_name: str = "BotVision",
    queue_size: int = 2,
) -> Renderer:
    """Return a renderer matching the flags.

    Parameters
    ----------
    mode_debug : bool
        When False, returns a NullRenderer (zero-cost). When True, the backend
        decides the actual implementation.
    backend : str
        "opencv" (default) or "off". Unknown values fall back to "off".
    fps : int
        Target render frames per second (OpenCV backend).
    window_name : str
        Title of the debug window.
    queue_size : int
        Max buffered frames for the renderer queue (drop-oldest policy).

    Returns
    -------
    Renderer
    """
    if not mode_debug:
        return NullRenderer()

    backend = (backend or "off").lower()
    if backend in ("off", "none", "null", "disable", "disabled"):
        return NullRenderer()

    if backend == "opencv":
        cfg = RenderConfig(
            backend="opencv",
            window_name=window_name,
            target_fps=max(0, int(fps)),
            queue_size=max(1, int(queue_size)),
        )
        return OpenCVRenderer(cfg=cfg)

    # Fallback: unknown backend -> no-op
    logger.warning("Unknown render backend '%s'; using NullRenderer.", backend)
    return NullRenderer()
