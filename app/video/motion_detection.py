"""Motion-based gating for fire/smoke candidates.

# FUTURE:
# - Background subtraction (MOG2 / KNN) to mask static pixels.
# - Optical flow (Farneback / Lucas-Kanade) on candidate regions to verify
#   the upward, turbulent motion characteristic of real fire/smoke.
# - Combine motion mask with the SEGMENT stage output via AND, so only
#   moving fire-colored regions survive into DETECT.
"""

from __future__ import annotations

import cv2
import numpy as np


def motion_mask(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> np.ndarray:
    """Return a binary mask of pixels with significant motion between frames using absolute difference and dilation."""
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(prev_gray, curr_gray)
    diff = cv2.GaussianBlur(diff, (9, 9), 0)

    # Threshold to identify significant moving pixels
    _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)

    # Open mask to eliminate isolated high-frequency noise points
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, open_kernel)

    # Dilate mask to make it continuous and cover candidate edges
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    thresh = cv2.dilate(thresh, dilate_kernel, iterations=2)

    return thresh
