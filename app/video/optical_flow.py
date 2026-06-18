"""Optical Flow algorithms for validating fire/smoke motion behaviors."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.detection import Detection


def calculate_dense_flow(prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
    """Calculate Farneback dense optical flow between two grayscale frames."""
    return cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def verify_turbulent_upward_flow(
    flow: np.ndarray,
    detection: Detection,
    min_upward_speed: float = 0.5,
    min_upward_fraction: float = 0.35,
) -> tuple[bool, float]:
    """Verify if motion vectors inside the detection bounding box correspond to fire/smoke.

    Fire/smoke rises upwards (negative dy in image coordinates) and shows turbulent directions.

    Returns:
        Tuple of (is_valid, upward_fraction)
    """
    bbox = detection.bbox
    x, y, w, h = bbox.x, bbox.y, bbox.w, bbox.h

    # Extract flow inside the bounding box
    bbox_flow = flow[y:y+h, x:x+w]
    if bbox_flow.size == 0:
        return True, 1.0

    vx = bbox_flow[..., 0]
    vy = bbox_flow[..., 1]

    # Calculate fraction of vectors moving upward (vy < -0.05 to ignore static noise)
    upward_mask = vy < -0.05
    upward_count = np.sum(upward_mask)
    total_count = vy.size

    upward_fraction = float(upward_count) / float(total_count) if total_count > 0 else 0.0
    mean_vy = float(np.mean(vy))

    # Calculate direction variance to detect turbulence
    angles = np.arctan2(vy, vx)
    angle_std = float(np.std(angles)) if total_count > 0 else 0.0

    # Verification:
    # 1. Must show a significant portion of upward flow or mean upward speed
    # 2. Filter out highly uniform horizontal flows (like vehicles driving past)
    is_upward = (upward_fraction >= min_upward_fraction) or (mean_vy < -min_upward_speed)

    mean_vx = float(np.mean(np.abs(vx)))
    is_horizontal_uniform = (mean_vx > 2.5 * max(0.1, abs(mean_vy))) and (angle_std < 0.25)

    is_valid = is_upward and not is_horizontal_uniform
    return is_valid, upward_fraction
