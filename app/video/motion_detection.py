"""Motion-based gating for fire/smoke candidates.

# FUTURE:
# - Background subtraction (MOG2 / KNN) to mask static pixels.
# - Optical flow (Farneback / Lucas-Kanade) on candidate regions to verify
#   the upward, turbulent motion characteristic of real fire/smoke.
# - Combine motion mask with the SEGMENT stage output via AND, so only
#   moving fire-colored regions survive into DETECT.
"""

from __future__ import annotations

import numpy as np


def motion_mask(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
    """Return a binary mask of pixels with significant motion between frames."""
    raise NotImplementedError("Motion detection not yet implemented.")
