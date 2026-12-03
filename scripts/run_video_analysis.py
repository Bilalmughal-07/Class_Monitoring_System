"""Run anonymous video inference from the command line."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings
from src.pipeline.video_processor import process_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--landmarker", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument(
        "--hand-landmarker", type=Path, default=Path("models/hand_landmarker.task")
    )
    parser.add_argument(
        "--object-detector", type=Path, default=Path("models/efficientdet_lite0.tflite")
    )
    parser.add_argument("--model", type=Path, default=Path("models/attentiveness_pipeline.joblib"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/runs/latest"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = process_video(
        args.input,
        landmarker_path=args.landmarker,
        model_path=args.model,
        settings=load_settings(),
        output_video=args.output_dir / "annotated.mp4",
        output_csv=args.output_dir / "predictions.csv",
        output_manifest=args.output_dir / "manifest.json",
        hand_landmarker_path=args.hand_landmarker,
        object_detector_path=args.object_detector,
    )
    print(result.output_video)
    print(result.preview_image)
    print(result.output_csv)
    print(result.output_manifest)
    print(result.window_summary_csv)
    print(result.face_summary_csv)
    print(result.summary_json)
    print(result.manifest["aggregate"])


if __name__ == "__main__":
    main()
