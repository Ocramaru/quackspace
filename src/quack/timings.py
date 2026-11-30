"""Per-stage timings of the last CLI search, kept in `.quack/last_search.json`.

`quack search` writes them and `quack doctor` reads them back to flag slow stages.
"""

import json
import time
from pathlib import Path

FILE_NAME = "last_search.json"
SLOW_STAGE_SECONDS = 2.0


class Clock:
    """Times consecutive named stages into a dict; `close` ends the last one."""

    def __init__(self, stages: dict[str, float] | None) -> None:
        self.stages = stages  # stage name to seconds; None records nothing
        self.stage: str | None = None  # the stage running now
        self.started = 0.0  # perf_counter at its start

    def start(self, stage: str) -> str:
        """End the running stage, start *stage* and return its name."""
        self.close()
        self.stage, self.started = stage, time.perf_counter()
        return stage

    def close(self) -> None:
        if self.stages is not None and self.stage is not None:
            self.stages[self.stage] = time.perf_counter() - self.started
        self.stage = None


def save(root: Path, query: str, stages: dict[str, float]) -> None:
    """Record the stage timings of a search; a write failure is ignored."""
    try:
        (root / ".quack" / FILE_NAME).write_text(json.dumps({"query": query, "timings": stages}, indent=2))
    except OSError:
        pass


def load(root: Path) -> tuple[str, dict[str, float]] | None:
    """The last recorded (query, timings), or None when there is no usable record."""
    try:
        record = json.loads((root / ".quack" / FILE_NAME).read_text())
        return str(record["query"]), {str(stage): float(seconds) for stage, seconds in record["timings"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def slow(stages: dict[str, float]) -> list[tuple[str, float]]:
    """Stages over SLOW_STAGE_SECONDS, slowest first."""
    return sorted(((stage, seconds) for stage, seconds in stages.items() if seconds > SLOW_STAGE_SECONDS), key=lambda item: -item[1])


def format_stages(stages: dict[str, float]) -> str:
    """One line per stage: `  Searching full text    0.012s`."""
    width = max((len(stage) for stage in stages), default=0)
    return "\n".join(f"  {stage:<{width}}  {seconds:.3f}s" for stage, seconds in stages.items())
