"""
Shared utility classes used across play.py and other scripts.

Contents:
  FPSCounter  — rolling FPS measurement from frame timestamps
"""


class FPSCounter:
    """
    Rolling FPS counter based on the last N frame timestamps.

    Usage:
        counter = FPSCounter()
        while True:
            counter.tick()          # call once per rendered frame
            print(counter.fps)      # read current FPS at any time
    """

    def __init__(self, window: int = 30):
        """
        Args:
            window: number of recent frames to average over.
        """
        self._times: list[float] = []
        self._window = window

    def tick(self):
        """Record the current timestamp as a new frame."""
        import time
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times = self._times[-self._window:]

    @property
    def fps(self) -> float:
        """Current rolling FPS estimate."""
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._times) - 1) / elapsed
