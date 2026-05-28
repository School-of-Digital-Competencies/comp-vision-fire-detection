"""Drawing helpers for the final detection visualization."""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas.detection import Detection, DetectionLabel


_LABEL_COLORS_BGR: dict[DetectionLabel, tuple[int, int, int]] = {
    DetectionLabel.FIRE: (0, 0, 255),     # red
    DetectionLabel.SMOKE: (180, 180, 180),  # light gray
}


def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of ``image_bgr`` with bboxes + labels drawn over it."""
    out = image_bgr.copy()
    for det in detections:
        color = _LABEL_COLORS_BGR[det.label]
        x, y, w, h = det.bbox.x, det.bbox.y, det.bbox.w, det.bbox.h
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        text = f"{det.label.value} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(
            out, text, (x + 2, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return out
