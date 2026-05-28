"""Strategy interface for the SEGMENT stage.

Fire and smoke segmentation are intentionally separate classes — they have
different visual signatures and will likely diverge further when ML models
are added.

# FUTURE:
# Add semantic segmentation strategies (UNet, DeepLab) by subclassing
# SegmenterBase. The orchestrator should accept any SegmenterBase pair.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SegmenterBase(ABC):
    """Returns a binary uint8 mask (0 / 255) of candidate regions."""

    name: str = "base"

    @abstractmethod
    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return a 2-D ``uint8`` mask with the same H, W as ``image_bgr``."""
