"""Morphological cleaner: open → close → connected-component area filter."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.clean.base import CleanerBase


class MorphologyCleaner(CleanerBase):
    name = "morphology"

    def __init__(
        self,
        open_kernel: int = 3,
        close_kernel: int = 5,
        min_component_area: int = 200,
    ) -> None:
        self._open_k = self._make_kernel(open_kernel)
        self._close_k = self._make_kernel(close_kernel)
        self.min_component_area = min_component_area

    @staticmethod
    def _make_kernel(size: int) -> np.ndarray:
        size = max(1, int(size))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

    def clean(self, mask: np.ndarray) -> np.ndarray:
        # Binarize defensively (anything > 0 → 255)
        m = np.where(mask > 0, 255, 0).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self._open_k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._close_k)

        if self.min_component_area > 0:
            num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros_like(m)
            # label 0 = background
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] >= self.min_component_area:
                    keep[labels == i] = 255
            m = keep
        return m
