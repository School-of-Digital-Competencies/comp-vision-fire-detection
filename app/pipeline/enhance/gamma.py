"""Gamma correction via lookup table."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.enhance.base import EnhancerBase


class GammaCorrectionEnhancer(EnhancerBase):
    name = "gamma"

    def __init__(self, gamma: float = 1.0) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be > 0")
        self.gamma = gamma
        inv = 1.0 / gamma
        self._lut = np.array(
            [((i / 255.0) ** inv) * 255 for i in range(256)],
            dtype=np.uint8,
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        return cv2.LUT(image, self._lut)
