"""Gaussian blur denoiser."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.enhance.base import EnhancerBase


class GaussianBlurEnhancer(EnhancerBase):
    name = "gaussian"

    def __init__(self, kernel_size: int = 5, sigma: float = 0.0) -> None:
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError("kernel_size must be a positive odd integer")
        self.kernel_size = kernel_size
        self.sigma = sigma

    def apply(self, image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (self.kernel_size, self.kernel_size), self.sigma)
