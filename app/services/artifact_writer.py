"""Writes a per-run output directory and returns URL-style references."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2

from app.config.settings import get_settings
from app.pipeline.orchestrator import PipelineResult
from app.schemas.response import Artifacts, VideoArtifacts
from app.utils.visualization import draw_detections


_FILES = {
    "original": "original.jpg",
    "enhanced": "enhanced.jpg",
    "fire_mask": "fire_mask.png",
    "smoke_mask": "smoke_mask.png",
    "cleaned_fire_mask": "cleaned_fire_mask.png",
    "cleaned_smoke_mask": "cleaned_smoke_mask.png",
    "detection_visualization": "detections.jpg",
    "result_json": "result.json",
}


class ArtifactWriter:
    """Writes pipeline results to ``<output_dir>/run_<timestamp>_<id>/``.

    The base ``output_dir`` is mounted by FastAPI at ``settings.static_url``,
    so the returned URLs are directly fetchable from the client.
    """

    def __init__(self, output_dir: Path | None = None, static_url: str | None = None) -> None:
        settings = get_settings()
        self.output_dir = Path(output_dir or settings.output_dir)
        self.static_url = (static_url or settings.static_url).rstrip("/")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(self, result: PipelineResult) -> tuple[str, Artifacts]:
        run_id = self._make_run_id()
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        viz = draw_detections(result.original, result.detections)

        cv2.imwrite(str(run_dir / _FILES["original"]), result.original)
        cv2.imwrite(str(run_dir / _FILES["enhanced"]), result.enhanced)
        cv2.imwrite(str(run_dir / _FILES["fire_mask"]), result.fire_mask)
        cv2.imwrite(str(run_dir / _FILES["smoke_mask"]), result.smoke_mask)
        cv2.imwrite(str(run_dir / _FILES["cleaned_fire_mask"]), result.cleaned_fire_mask)
        cv2.imwrite(str(run_dir / _FILES["cleaned_smoke_mask"]), result.cleaned_smoke_mask)
        cv2.imwrite(str(run_dir / _FILES["detection_visualization"]), viz)

        result_payload = {
            "decision": result.decision.model_dump(mode="json"),
            "detections": [d.model_dump(mode="json") for d in result.detections],
            "timings_ms": result.timings_ms,
        }
        (run_dir / _FILES["result_json"]).write_text(
            json.dumps(result_payload, indent=2),
            encoding="utf-8",
        )

        artifacts = Artifacts(
            original=self._url(run_id, _FILES["original"]),
            enhanced=self._url(run_id, _FILES["enhanced"]),
            fire_mask=self._url(run_id, _FILES["fire_mask"]),
            smoke_mask=self._url(run_id, _FILES["smoke_mask"]),
            cleaned_fire_mask=self._url(run_id, _FILES["cleaned_fire_mask"]),
            cleaned_smoke_mask=self._url(run_id, _FILES["cleaned_smoke_mask"]),
            detection_visualization=self._url(run_id, _FILES["detection_visualization"]),
            result_json=self._url(run_id, _FILES["result_json"]),
        )
        return run_id, artifacts

    @staticmethod
    def _make_run_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"run_{ts}_{uuid.uuid4().hex[:6]}"

    def _url(self, run_id: str, filename: str) -> str:
        return f"{self.static_url}/{run_id}/{filename}"


class VideoArtifactWriter:
    """Writes video results to ``<output_dir>/run_<timestamp>_<id>/``.

    Saves the original video and creates an annotated video showing the detections.
    """

    def __init__(self, output_dir: Path | None = None, static_url: str | None = None) -> None:
        settings = get_settings()
        self.output_dir = Path(output_dir or settings.output_dir)
        self.static_url = (static_url or settings.static_url).rstrip("/")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_video(
        self,
        original_video_bytes: bytes,
        original_filename: str,
        results: list[PipelineResult],
        overall_decision: Any,
        target_fps: float = 5.0,
    ) -> tuple[str, VideoArtifacts]:
        run_id = self._make_run_id()
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save original video file
        suffix = Path(original_filename).suffix or ".mp4"
        orig_video_name = f"original{suffix}"
        orig_video_path = run_dir / orig_video_name
        orig_video_path.write_bytes(original_video_bytes)

        # Build and save annotated video file
        annotated_video_name = "detections.mp4"
        annotated_video_path = run_dir / annotated_video_name

        if results:
            h, w = results[0].original.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            out_video = cv2.VideoWriter(
                str(annotated_video_path),
                fourcc,
                target_fps,
                (w, h),
            )
            try:
                for res in results:
                    annotated_frame = draw_detections(res.original, res.detections)
                    out_video.write(annotated_frame)
            finally:
                out_video.release()

        # Write final consolidated result.json
        result_payload = {
            "decision": overall_decision.model_dump(mode="json"),
            "frames": [
                {
                    "frame_index": idx,
                    "decision": res.decision.model_dump(mode="json"),
                    "detections": [d.model_dump(mode="json") for d in res.detections],
                }
                for idx, res in enumerate(results)
            ]
        }
        (run_dir / "result.json").write_text(
            json.dumps(result_payload, indent=2),
            encoding="utf-8",
        )

        # Find the frame results with the highest confidence fire/smoke detections
        best_fire_res = None
        best_fire_conf = -1.0
        for res in results:
            if res.decision.fire_detected and res.decision.confidence > best_fire_conf:
                best_fire_conf = res.decision.confidence
                best_fire_res = res

        best_smoke_res = None
        best_smoke_conf = -1.0
        for res in results:
            if res.decision.smoke_detected and res.decision.confidence > best_smoke_conf:
                best_smoke_conf = res.decision.confidence
                best_smoke_res = res

        best_fire_url = None
        if best_fire_res is not None:
            best_fire_img = draw_detections(best_fire_res.original, best_fire_res.detections)
            cv2.imwrite(str(run_dir / "best_fire.jpg"), best_fire_img)
            best_fire_url = self._url(run_id, "best_fire.jpg")

        best_smoke_url = None
        if best_smoke_res is not None:
            best_smoke_img = draw_detections(best_smoke_res.original, best_smoke_res.detections)
            cv2.imwrite(str(run_dir / "best_smoke.jpg"), best_smoke_img)
            best_smoke_url = self._url(run_id, "best_smoke.jpg")

        artifacts = VideoArtifacts(
            original_video=self._url(run_id, orig_video_name),
            annotated_video=self._url(run_id, annotated_video_name),
            result_json=self._url(run_id, "result.json"),
            best_fire_frame=best_fire_url,
            best_smoke_frame=best_smoke_url,
        )
        return run_id, artifacts

    @staticmethod
    def _make_run_id() -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"run_{ts}_{uuid.uuid4().hex[:6]}"

    def _url(self, run_id: str, filename: str) -> str:
        return f"{self.static_url}/{run_id}/{filename}"
