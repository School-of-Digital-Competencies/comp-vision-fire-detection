"""CLI: run the pipeline on a single image without starting the API.

Usage:
    python scripts/run_sample.py path/to/image.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make 'app' importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.orchestrator import PipelineOrchestrator  # noqa: E402
from app.services.artifact_writer import ArtifactWriter  # noqa: E402
from app.services.image_io import decode_image_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the fire/smoke detection pipeline on one or more images.")
    parser.add_argument("images", type=Path, nargs="+", help="Path(s) to JPG/PNG images")
    args = parser.parse_args()

    orchestrator = PipelineOrchestrator.from_settings()
    writer = ArtifactWriter()
    summaries = []
    exit_code = 0

    for img_path in args.images:
        if not img_path.exists():
            print(f"error: image not found: {img_path}", file=sys.stderr)
            exit_code = 2
            continue

        try:
            image = decode_image_bytes(img_path.read_bytes(), img_path.name)
        except Exception as exc:
            print(f"error: failed to decode {img_path}: {exc}", file=sys.stderr)
            exit_code = 2
            continue

        result = orchestrator.run(image)
        run_id, artifacts = writer.write(result)

        summary = {
            "image": str(img_path),
            "run_id": run_id,
            "decision": result.decision.model_dump(mode="json"),
            "detections": [d.model_dump(mode="json") for d in result.detections],
            "artifacts": artifacts.model_dump(),
            "timings_ms": result.timings_ms,
        }
        summaries.append(summary)

    if len(summaries) == 1:
        print(json.dumps(summaries[0], indent=2))
    elif len(summaries) > 1:
        print(json.dumps(summaries, indent=2))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
