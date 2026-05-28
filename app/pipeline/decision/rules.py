"""Rule-based decision maker.

Reads thresholds from the ``decision`` block of config.yaml.

# FUTURE: replace with ML classifier or temporal voting — the strategy
# interface (DecisionMakerBase) makes this a single-line swap in the
# orchestrator.
"""

from __future__ import annotations

from app.pipeline.decision.base import DecisionMakerBase
from app.schemas.decision import Decision, RiskLevel
from app.schemas.detection import Detection, DetectionLabel


class RuleBasedDecisionMaker(DecisionMakerBase):
    name = "rules"

    def __init__(
        self,
        fire_confidence_threshold: float = 0.30,
        smoke_confidence_threshold: float = 0.25,
        risk_levels: dict[str, float] | None = None,
    ) -> None:
        self.fire_threshold = fire_confidence_threshold
        self.smoke_threshold = smoke_confidence_threshold
        levels = risk_levels or {"high": 0.70, "medium": 0.45, "low": 0.20}
        self.high = levels["high"]
        self.medium = levels["medium"]
        self.low = levels["low"]

    def decide(self, detections: list[Detection]) -> Decision:
        fire_conf = max(
            (d.confidence for d in detections if d.label == DetectionLabel.FIRE),
            default=0.0,
        )
        smoke_conf = max(
            (d.confidence for d in detections if d.label == DetectionLabel.SMOKE),
            default=0.0,
        )

        fire_detected = fire_conf >= self.fire_threshold
        smoke_detected = smoke_conf >= self.smoke_threshold

        # Decision-level confidence: fire takes priority, then smoke.
        if fire_detected and smoke_detected:
            confidence = max(fire_conf, smoke_conf)
        elif fire_detected:
            confidence = fire_conf
        elif smoke_detected:
            confidence = smoke_conf
        else:
            confidence = max(fire_conf, smoke_conf)

        risk = self._risk_level(fire_detected, smoke_detected, confidence)
        return Decision(
            fire_detected=fire_detected,
            smoke_detected=smoke_detected,
            risk_level=risk,
            confidence=round(confidence, 4),
        )

    def _risk_level(
        self, fire_detected: bool, smoke_detected: bool, confidence: float
    ) -> RiskLevel:
        if not (fire_detected or smoke_detected):
            return RiskLevel.NONE
        # Fire + smoke together is always at least HIGH.
        if fire_detected and smoke_detected:
            return RiskLevel.HIGH
        if confidence >= self.high:
            return RiskLevel.HIGH
        if confidence >= self.medium:
            return RiskLevel.MEDIUM
        if confidence >= self.low:
            return RiskLevel.LOW
        return RiskLevel.LOW
