"""Decision-level schemas (final output of the DECISION stage)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Decision(BaseModel):
    fire_detected: bool
    smoke_detected: bool
    risk_level: RiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
