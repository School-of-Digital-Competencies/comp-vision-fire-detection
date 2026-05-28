"""Lightweight timing helper used by the orchestrator."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def stage_timer(timings: dict[str, float], name: str) -> Iterator[None]:
    """Record elapsed wall-clock time (ms) of the wrapped block under ``name``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = (time.perf_counter() - start) * 1000.0
