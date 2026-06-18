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

import numpy as np

from app.schemas.decision import Decision, RiskLevel


class TemporalSmoother:
    """Sliding window k-of-n temporal smoother for frame-by-frame decisions."""

    def __init__(
        self,
        window: int = 5,
        k: int = 3,
        high_threshold: float | None = None,
        medium_threshold: float | None = None,
        low_threshold: float | None = None,
    ) -> None:
        self.window = window
        self.k = k
        self._buf: deque[Decision] = deque(maxlen=window)

        if high_threshold is None or medium_threshold is None or low_threshold is None:
            try:
                from app.config.settings import get_settings
                settings = get_settings()
                decision_cfg = settings.raw.get("decision", {})
                risk_cfg = decision_cfg.get("risk_levels", {})
                self.high = risk_cfg.get("high", 0.70)
                self.medium = risk_cfg.get("medium", 0.45)
                self.low = risk_cfg.get("low", 0.20)
            except Exception:
                self.high = high_threshold or 0.70
                self.medium = medium_threshold or 0.45
                self.low = low_threshold or 0.20
        else:
            self.high = high_threshold
            self.medium = medium_threshold
            self.low = low_threshold

    def push(self, decision: Decision) -> Decision:
        self._buf.append(decision)

        # Fire/smoke is detected if they occur in at least K of the last N frames
        votes_fire = sum(1 for d in self._buf if d.fire_detected)
        votes_smoke = sum(1 for d in self._buf if d.smoke_detected)

        fire_detected = votes_fire >= self.k
        smoke_detected = votes_smoke >= self.k

        # Smooth confidence
        confidences = [d.confidence for d in self._buf]
        confidence = float(np.mean(confidences)) if confidences else 0.0

        # Calculate risk level
        if fire_detected and smoke_detected:
            risk = RiskLevel.HIGH
        elif fire_detected or smoke_detected:
            if confidence >= self.high:
                risk = RiskLevel.HIGH
            elif confidence >= self.medium:
                risk = RiskLevel.MEDIUM
            else:
                risk = RiskLevel.LOW
        else:
            risk = RiskLevel.NONE

        return Decision(
            fire_detected=fire_detected,
            smoke_detected=smoke_detected,
            risk_level=risk,
            confidence=round(confidence, 4),
        )

    def reset(self) -> None:
        self._buf.clear()


def aggregate(
    decisions: Iterable[Decision],
    high_threshold: float | None = None,
    medium_threshold: float | None = None,
    low_threshold: float | None = None,
) -> Decision:
    """Aggregate per-frame smoothed decisions into an overall video decision."""
    dec_list = list(decisions)
    if not dec_list:
        return Decision(
            fire_detected=False,
            smoke_detected=False,
            risk_level=RiskLevel.NONE,
            confidence=0.0,
        )

    if high_threshold is None or medium_threshold is None or low_threshold is None:
        try:
            from app.config.settings import get_settings
            settings = get_settings()
            decision_cfg = settings.raw.get("decision", {})
            risk_cfg = decision_cfg.get("risk_levels", {})
            high = risk_cfg.get("high", 0.70)
            medium = risk_cfg.get("medium", 0.45)
            low = risk_cfg.get("low", 0.20)
        except Exception:
            high = high_threshold or 0.70
            medium = medium_threshold or 0.45
            low = low_threshold or 0.20
    else:
        high = high_threshold
        medium = medium_threshold
        low = low_threshold

    # Detected if present in at least 20% of frames
    fire_detected = sum(1 for d in dec_list if d.fire_detected) >= max(1, len(dec_list) // 5)
    smoke_detected = sum(1 for d in dec_list if d.smoke_detected) >= max(1, len(dec_list) // 5)

    confidence = max((d.confidence for d in dec_list), default=0.0)

    if fire_detected and smoke_detected:
        risk = RiskLevel.HIGH
    elif fire_detected or smoke_detected:
        if confidence >= high:
            risk = RiskLevel.HIGH
        elif confidence >= medium:
            risk = RiskLevel.MEDIUM
        else:
            risk = RiskLevel.LOW
    else:
        risk = RiskLevel.NONE

    return Decision(
        fire_detected=fire_detected,
        smoke_detected=smoke_detected,
        risk_level=risk,
        confidence=round(confidence, 4),
    )
