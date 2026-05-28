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
    parser = argparse.ArgumentParser(description="Run the fire/smoke detection pipeline on one image.")
    parser.add_argument("image", type=Path, help="Path to a JPG/PNG image")
    args = parser.parse_args()

    if not args.image.exists():
        print(f"error: image not found: {args.image}", file=sys.stderr)
        return 2

    image = decode_image_bytes(args.image.read_bytes(), args.image.name)

    orchestrator = PipelineOrchestrator.from_settings()
    writer = ArtifactWriter()

    result = orchestrator.run(image)
    run_id, artifacts = writer.write(result)

    summary = {
        "run_id": run_id,
        "decision": result.decision.model_dump(mode="json"),
        "detections": [d.model_dump(mode="json") for d in result.detections],
        "artifacts": artifacts.model_dump(),
        "timings_ms": result.timings_ms,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
