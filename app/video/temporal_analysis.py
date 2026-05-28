"""Temporal aggregation across frames.

# FUTURE:
# - Smooth per-frame Decision objects with a sliding window.
# - Require k-of-n consecutive frames to flip fire_detected → True.
# - Track detections across frames using IoU + Hungarian assignment.
# - Decay confidence linearly when a region disappears for >M frames.
# - Emit "alert" events only on stable transitions, not every frame.
"""

from __future__ import annotations

from collections import deque
from typing import Iterable

from app.schemas.decision import Decision


class TemporalSmoother:
    """Placeholder for k-of-n temporal voting on Decision objects."""

    def __init__(self, window: int = 5, k: int = 3) -> None:
        self.window = window
        self.k = k
        self._buf: deque[Decision] = deque(maxlen=window)

    def push(self, decision: Decision) -> Decision:
        raise NotImplementedError("Temporal smoothing not yet implemented.")

    def reset(self) -> None:
        self._buf.clear()


def aggregate(decisions: Iterable[Decision]) -> Decision:
    raise NotImplementedError("Temporal aggregation not yet implemented.")
