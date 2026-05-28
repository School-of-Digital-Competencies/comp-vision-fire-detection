"""HSV-threshold fire segmenter.

Fires occupy multiple disjoint HSV ranges (red wraps around the hue circle,
plus orange and yellow). We OR several ``cv2.inRange`` masks together.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.pipeline.segment.base import SegmenterBase


class HSVFireSegmenter(SegmenterBase):
    name = "fire_hsv"

    def __init__(self, hsv_ranges: list[dict[str, Any]]) -> None:
        if not hsv_ranges:
            raise ValueError("HSVFireSegmenter requires at least one HSV range")
        self._ranges: list[tuple[np.ndarray, np.ndarray]] = [
            (np.asarray(r["lower"], dtype=np.uint8),
             np.asarray(r["upper"], dtype=np.uint8))
            for r in hsv_ranges
        ]

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        h, w = hsv.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for lower, upper in self._ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        return mask
