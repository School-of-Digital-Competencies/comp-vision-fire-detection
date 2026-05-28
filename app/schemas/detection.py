"""Detection-level schemas (per-object output of the DETECT stage)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DetectionLabel(str, Enum):
    FIRE = "fire"
    SMOKE = "smoke"


class BBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (x, y, w, h)."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)

    def as_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


class Detection(BaseModel):
    """A single detected fire- or smoke-like region."""

    label: DetectionLabel
    bbox: BBox
    area: int = Field(ge=0, description="Contour area in pixels")
    confidence: float = Field(ge=0.0, le=1.0)
