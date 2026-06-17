"""Video orchestrator — runs detection over video frames with motion gating and temporal smoothing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.pipeline.orchestrator import PipelineOrchestrator, PipelineResult
from app.video.frame_extractor import extract_frames
from app.video.motion_detection import motion_mask
from app.video.temporal_analysis import TemporalSmoother, aggregate


class VideoOrchestrator:
    """Orchestrate video frame-by-frame processing with motion differencing and temporal voting."""

    def __init__(
        self,
        image_orchestrator: PipelineOrchestrator,
        target_fps: float | None = 5.0,
        window: int = 5,
        k: int = 3,
        subtractor_type: str = "mog2",
        history: int = 100,
        var_threshold: float = 24.0,
        detect_shadows: bool = True,
    ) -> None:
        self.img_orchestrator = image_orchestrator
        self.target_fps = target_fps
        self.smoother = TemporalSmoother(window=window, k=k)
        self.subtractor_type = subtractor_type
        self.history = history
        self.var_threshold = var_threshold
        self.detect_shadows = detect_shadows

    def process_video(self, video_path: Path | str) -> tuple[Any, list[PipelineResult]]:
        """Process video frame-by-frame, applying motion differencing and temporal smoothing.

        Returns:
            Tuple of (overall_decision, list_of_per_frame_pipeline_results)
        """
        self.smoother.reset()
        frames = list(extract_frames(video_path, target_fps=self.target_fps))
        results: list[PipelineResult] = []

        # Instantiate background subtractor based on configuration
        if self.subtractor_type.lower() == "knn":
            fgbg = cv2.createBackgroundSubtractorKNN(
                history=self.history,
                detectShadows=self.detect_shadows,
            )
        else:
            fgbg = cv2.createBackgroundSubtractorMOG2(
                history=self.history,
                varThreshold=self.var_threshold,
                detectShadows=self.detect_shadows,
            )

        for idx, frame in enumerate(frames):
            # Compute raw foreground mask using statistical background subtraction
            fgmask = fgbg.apply(frame)

            # Keep only foreground (value 255); exclude shadows (value 127) and background (0)
            _, motion = cv2.threshold(fgmask, 200, 255, cv2.THRESH_BINARY)

            # Apply morphological cleaning to the motion mask
            # Open kernel to eliminate high-frequency noise
            open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            motion = cv2.morphologyEx(motion, cv2.MORPH_OPEN, open_kernel)

            # Dilate kernel to make it continuous and cover candidate edges
            dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            motion = cv2.dilate(motion, dilate_kernel, iterations=2)

            # Handle the first frame specifically: MOG2's history is empty, 
            # so the first frame's fgmask is entirely foreground. To filter out static objects 
            # on the first frame, we combine it with motion differencing relative to frame 1.
            if idx == 0 and len(frames) > 1:
                diff_motion = motion_mask(frame, frames[1])
                motion = cv2.bitwise_and(motion, diff_motion)

            # 2. Image Enhancement
            enhanced = self.img_orchestrator.enhancer.apply(frame)

            # 3. Segmentation
            fire_mask = self.img_orchestrator.fire_segmenter.segment(enhanced)
            smoke_mask = self.img_orchestrator.smoke_segmenter.segment(enhanced)

            # 4. Gating (AND with motion mask to discard stationary pixels)
            fire_mask = cv2.bitwise_and(fire_mask, motion)
            smoke_mask = cv2.bitwise_and(smoke_mask, motion)

            # 5. Cleaning
            cleaned_fire = self.img_orchestrator.cleaner.clean(fire_mask)
            cleaned_smoke = self.img_orchestrator.cleaner.clean(smoke_mask)

            # 6. Detection
            fire_dets = self.img_orchestrator.fire_detector.detect(cleaned_fire, enhanced)
            smoke_dets = self.img_orchestrator.smoke_detector.detect(cleaned_smoke, enhanced)
            detections = fire_dets + smoke_dets

            # 7. Decision
            frame_decision = self.img_orchestrator.decision_maker.decide(detections)

            # 8. Sliding window temporal smoothing
            smoothed_decision = self.smoother.push(frame_decision)

            results.append(
                PipelineResult(
                    original=frame,
                    enhanced=enhanced,
                    fire_mask=fire_mask,
                    smoke_mask=smoke_mask,
                    cleaned_fire_mask=cleaned_fire,
                    cleaned_smoke_mask=cleaned_smoke,
                    detections=detections,
                    decision=smoothed_decision,
                    timings_ms={},
                )
            )

        # Compile overall video decision
        overall_decision = aggregate([r.decision for r in results])
        return overall_decision, results
