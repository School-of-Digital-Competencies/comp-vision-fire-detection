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
    ) -> None:
        self.img_orchestrator = image_orchestrator
        self.target_fps = target_fps
        self.smoother = TemporalSmoother(window=window, k=k)

    def process_video(self, video_path: Path | str) -> tuple[Any, list[PipelineResult]]:
        """Process video frame-by-frame, applying motion differencing and temporal smoothing.

        Returns:
            Tuple of (overall_decision, list_of_per_frame_pipeline_results)
        """
        self.smoother.reset()
        frames = list(extract_frames(video_path, target_fps=self.target_fps))
        results: list[PipelineResult] = []

        prev_frame: np.ndarray | None = None

        for frame in frames:
            if prev_frame is not None:
                # 1. Motion gating
                motion = motion_mask(prev_frame, frame)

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
            else:
                # First frame: run regular pipeline (motion differs require 2 frames)
                res = self.img_orchestrator.run(frame)
                smoothed_decision = self.smoother.push(res.decision)
                res.decision = smoothed_decision
                results.append(res)

            prev_frame = frame

        # Compile overall video decision
        overall_decision = aggregate([r.decision for r in results])
        return overall_decision, results
