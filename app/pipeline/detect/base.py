"""Strategy interface for the DETECT stage.

A detector consumes a (cleaned) binary mask plus the original BGR image
and returns a list of ``Detection`` objects. The image is passed in so
detectors can compute confidence from color/texture, not just mask area.

# FUTURE:
# - YOLODetector(DetectorBase) using ultralytics
# - CNNClassifierDetector for per-region scoring
# - TemporalTracker wrapping a base detector with frame-to-frame linking
# - OpticalFlowDetector for motion-based fire/smoke validation
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from app.schemas.detection import Detection


class DetectorBase(ABC):
    name: str = "base"

    @abstractmethod
    def detect(self, mask: np.ndarray, image_bgr: np.ndarray) -> list[Detection]:
        """Return a list of detections found in the cleaned mask."""
