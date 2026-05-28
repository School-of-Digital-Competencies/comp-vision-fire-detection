"""Smoke tests for the DECISION stage."""

from __future__ import annotations

from app.pipeline.decision import RuleBasedDecisionMaker
from app.schemas.decision import RiskLevel
from app.schemas.detection import BBox, Detection, DetectionLabel


def _det(label: DetectionLabel, conf: float) -> Detection:
    return Detection(label=label, bbox=BBox(x=0, y=0, w=10, h=10), area=100, confidence=conf)


def test_decision_none_for_empty_detections() -> None:
    d = RuleBasedDecisionMaker().decide([])
    assert d.fire_detected is False
    assert d.smoke_detected is False
    assert d.risk_level == RiskLevel.NONE
    assert d.confidence == 0.0


def test_decision_high_risk_when_fire_and_smoke() -> None:
    decider = RuleBasedDecisionMaker()
    d = decider.decide([
        _det(DetectionLabel.FIRE, 0.50),
        _det(DetectionLabel.SMOKE, 0.40),
    ])
    assert d.fire_detected and d.smoke_detected
    assert d.risk_level == RiskLevel.HIGH


def test_decision_high_risk_at_high_fire_confidence() -> None:
    decider = RuleBasedDecisionMaker()
    d = decider.decide([_det(DetectionLabel.FIRE, 0.85)])
    assert d.fire_detected and not d.smoke_detected
    assert d.risk_level == RiskLevel.HIGH


def test_decision_below_thresholds_is_none() -> None:
    decider = RuleBasedDecisionMaker()
    d = decider.decide([_det(DetectionLabel.FIRE, 0.05)])
    assert d.fire_detected is False
    assert d.smoke_detected is False
    assert d.risk_level == RiskLevel.NONE
