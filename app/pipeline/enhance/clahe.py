"""CLAHE (Contrast-Limited Adaptive Histogram Equalization) on luminance."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.enhance.base import EnhancerBase


class CLAHEEnhancer(EnhancerBase):
    """Applies CLAHE on the L channel of LAB to boost local contrast."""

    name = "clahe"

    def __init__(self, clip_limit: float = 2.5, tile_grid_size: int = 8) -> None:
        self._clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=(tile_grid_size, tile_grid_size),
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self._clahe.apply(l)
        merged = cv2.merge((l_eq, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
