"""Strategy interface for the DECISION stage.

# FUTURE:
# - MLDecisionMaker: feeds detection features to a small classifier.
# - TemporalVotingDecisionMaker: aggregates per-frame decisions over a window.
# - EnsembleDecisionMaker: combines rule-based + ML votes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas.decision import Decision
from app.schemas.detection import Detection


class DecisionMakerBase(ABC):
    name: str = "base"

    @abstractmethod
    def decide(self, detections: list[Detection]) -> Decision:
        """Aggregate per-detection results into a single decision."""
