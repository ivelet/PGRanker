"""Small dependency-free progress and ETA reporter for terminal and log use."""
from __future__ import annotations

import sys
import time


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "?"
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m"
    if minutes:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"


class ProgressReporter:
    """Rate-limited progress bar that remains legible in non-interactive logs."""

    def __init__(self, total: int, label: str, width: int = 24, updates: int = 25):
        self.total = max(1, int(total))
        self.label = str(label)
        self.width = int(width)
        self.started = time.perf_counter()
        self.last_printed = 0
        self.step = max(1, self.total // max(1, int(updates)))
        self.terminal = sys.stderr.isatty()
        self.update(0, force=True)

    def update(self, completed: int, suffix: str = "", force: bool = False) -> None:
        completed = min(max(0, int(completed)), self.total)
        if not force and completed < self.total and completed - self.last_printed < self.step:
            return
        elapsed = time.perf_counter() - self.started
        rate = completed / elapsed if completed and elapsed > 0 else 0.0
        eta = (self.total - completed) / rate if rate > 0 else None
        fraction = completed / self.total
        filled = min(self.width, int(round(self.width * fraction)))
        bar = "#" * filled + "-" * (self.width - filled)
        message = (
            f"[{bar}] {completed}/{self.total} {100*fraction:5.1f}% "
            f"elapsed={format_duration(elapsed)} eta={format_duration(eta)} "
            f"rate={rate:.2f}/s"
        )
        if suffix:
            message += f" {suffix}"
        prefix = "\r" if self.terminal else ""
        ending = "" if self.terminal and completed < self.total else "\n"
        print(prefix + self.label + " " + message, end=ending, file=sys.stderr, flush=True)
        self.last_printed = completed

    def finish(self, suffix: str = "") -> None:
        if self.last_printed < self.total:
            self.update(self.total, suffix=suffix, force=True)
