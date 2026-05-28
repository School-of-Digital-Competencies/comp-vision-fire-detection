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

import numpy as np


def extract_frames(source: str | Path, target_fps: float | None = None) -> Iterator[np.ndarray]:
    """Yield BGR frames from a video file or stream URL."""
    raise NotImplementedError("Video support not yet implemented (see FUTURE notes).")
