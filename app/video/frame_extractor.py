"""Frame extraction for video inputs.

# FUTURE:
# - Open video files / RTSP streams via cv2.VideoCapture.
# - Yield frames as a generator so the orchestrator can stream-process them.
# - Add frame buffering (deque[N]) for temporal context in detection.
# - Sample at a configurable FPS to balance throughput vs. latency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def extract_frames(source: str | Path, target_fps: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames from a video file or stream URL, skipping frames to target_fps if set."""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0  # default fallback

    skip_rate = 1
    if target_fps is not None and target_fps < fps:
        skip_rate = max(1, int(round(fps / target_fps)))

    count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if count % skip_rate == 0:
                yield frame
            count += 1
    finally:
        cap.release()
