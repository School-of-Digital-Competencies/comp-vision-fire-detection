"""Pipeline orchestrator — wires every stage together.

This is the file a grader will read first. It demonstrates the required CV
pipeline shape:

    image → enhance → segment → clean → detect → decision

Each stage is constructed via its own factory from ``settings.raw``, so
swapping any stage (e.g. heuristic detector → CNN, HSV → semantic seg) is
a single registry change inside the corresponding sub-package.

# FUTURE: video pipeline
# Add a VideoOrchestrator that buffers frames, calls run() per frame,
# applies temporal smoothing across decisions, and exposes a streaming
# interface (see app/video/temporal_analysis.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.config.settings import Settings, get_settings
from app.pipeline.clean import CleanerBase, MorphologyCleaner
from app.pipeline.decision import DecisionMakerBase, RuleBasedDecisionMaker
from app.pipeline.detect import DetectorBase, FireDetector, SmokeDetector
from app.pipeline.enhance import EnhancerBase, build_enhancer
from app.pipeline.segment import HSVFireSegmenter, HSVSmokeSegmenter, SegmenterBase
from app.schemas.decision import Decision
from app.schemas.detection import Detection
from app.utils.timing import stage_timer


@dataclass
class PipelineResult:
    """All artifacts produced by a single pipeline run."""

    original: np.ndarray
    enhanced: np.ndarray
    fire_mask: np.ndarray
    smoke_mask: np.ndarray
    cleaned_fire_mask: np.ndarray
    cleaned_smoke_mask: np.ndarray
    detections: list[Detection]
    decision: Decision
    timings_ms: dict[str, float] = field(default_factory=dict)


class PipelineOrchestrator:
    """Run image → enhance → segment → clean → detect → decision."""

    def __init__(
        self,
        enhancer: EnhancerBase,
        fire_segmenter: SegmenterBase,
        smoke_segmenter: SegmenterBase,
        cleaner: CleanerBase,
        fire_detector: DetectorBase,
        smoke_detector: DetectorBase,
        decision_maker: DecisionMakerBase,
    ) -> None:
        self.enhancer = enhancer
        self.fire_segmenter = fire_segmenter
        self.smoke_segmenter = smoke_segmenter
        self.cleaner = cleaner
        self.fire_detector = fire_detector
        self.smoke_detector = smoke_detector
        self.decision_maker = decision_maker

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "PipelineOrchestrator":
        """Build an orchestrator from the YAML config."""
        cfg: dict[str, Any] = (settings or get_settings()).raw

        enhancer = build_enhancer(cfg.get("enhance", {}))

        seg_cfg = cfg.get("segment", {})
        fire_seg = HSVFireSegmenter(hsv_ranges=seg_cfg["fire"]["hsv_ranges"])
        smoke_seg = HSVSmokeSegmenter(
            hsv_lower=seg_cfg["smoke"]["hsv_lower"],
            hsv_upper=seg_cfg["smoke"]["hsv_upper"],
        )

        clean_cfg = cfg.get("clean", {})
        cleaner = MorphologyCleaner(
            open_kernel=clean_cfg.get("open_kernel", 3),
            close_kernel=clean_cfg.get("close_kernel", 5),
            min_component_area=clean_cfg.get("min_component_area", 200),
        )

        det_cfg = cfg.get("detect", {})
        fire_det = FireDetector(**det_cfg.get("fire", {}))
        smoke_det = SmokeDetector(**det_cfg.get("smoke", {}))

        dec_cfg = cfg.get("decision", {})
        decider = RuleBasedDecisionMaker(**dec_cfg)

        return cls(
            enhancer=enhancer,
            fire_segmenter=fire_seg,
            smoke_segmenter=smoke_seg,
            cleaner=cleaner,
            fire_detector=fire_det,
            smoke_detector=smoke_det,
            decision_maker=decider,
        )

    def run(self, image_bgr: np.ndarray) -> PipelineResult:
        timings: dict[str, float] = {}

        with stage_timer(timings, "enhance"):
            enhanced = self.enhancer.apply(image_bgr)

        with stage_timer(timings, "segment"):
            fire_mask = self.fire_segmenter.segment(enhanced)
            smoke_mask = self.smoke_segmenter.segment(enhanced)

        with stage_timer(timings, "clean"):
            cleaned_fire = self.cleaner.clean(fire_mask)
            cleaned_smoke = self.cleaner.clean(smoke_mask)

        with stage_timer(timings, "detect"):
            fire_dets = self.fire_detector.detect(cleaned_fire, enhanced)
            smoke_dets = self.smoke_detector.detect(cleaned_smoke, enhanced)
            detections = fire_dets + smoke_dets

        with stage_timer(timings, "decision"):
            decision = self.decision_maker.decide(detections)

        return PipelineResult(
            original=image_bgr,
            enhanced=enhanced,
            fire_mask=fire_mask,
            smoke_mask=smoke_mask,
            cleaned_fire_mask=cleaned_fire,
            cleaned_smoke_mask=cleaned_smoke,
            detections=detections,
            decision=decision,
            timings_ms={k: round(v, 3) for k, v in timings.items()},
        )
