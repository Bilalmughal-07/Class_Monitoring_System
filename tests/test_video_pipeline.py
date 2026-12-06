from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

from src.config import load_settings
from src.pipeline.video_processor import process_video


class FakeLandmarkerRunner:
    def __init__(self, model_path):
        del model_path

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback

    def detect(self, frame_bgr, timestamp_ms):
        del frame_bgr, timestamp_ms
        landmarks = [
            {"x": 0.2 + (index % 20) * 0.02, "y": 0.2 + (index % 20) * 0.02} for index in range(300)
        ]
        return [landmarks]


def test_blank_video_completes_with_no_predictions(tmp_path: Path):
    source = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 120))
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    result = process_video(
        source,
        landmarker_path="models/face_landmarker.task",
        model_path="models/attentiveness_pipeline.joblib",
        settings=load_settings(),
        output_video=tmp_path / "annotated.mp4",
        output_csv=tmp_path / "predictions.csv",
        output_manifest=tmp_path / "manifest.json",
    )
    assert result.manifest["prediction_count"] == 0
    assert result.manifest["aggregate"]["attentive_rate"] is None
    assert len(result.frame_stats) == result.manifest["sampled_frames"]
    assert result.output_video.exists()
    with av.open(str(result.output_video)) as output:
        video_stream = output.streams.video[0]
        assert video_stream.codec_context.name == "h264"
        assert video_stream.codec_context.pix_fmt == "yuv420p"
        assert video_stream.frames == 3
    assert result.preview_image.exists()
    assert result.window_summary_csv.exists()
    assert result.face_summary_csv.exists()
    assert result.summary_json.exists()
    assert list(pd.read_csv(result.output_csv).columns) == [
        "video_name",
        "timestamp_ms",
        "window_id",
        "temporary_face_id",
        "temporary_face_index",
        "bbox_x",
        "bbox_y",
        "bbox_width",
        "bbox_height",
        "attentive_probability",
        "inattentive_probability",
        "confidence",
        "prediction",
        "quality_score",
        "sharpness",
        "raw_sharpness",
        "quality_reason",
        "uncertain_reason",
        "included_in_aggregate",
        "accepted_for_aggregation",
        "window_attentive_rate",
        "window_inattentive_rate",
        "window_uncertain_rate",
        "window_coverage",
    ]


def test_detected_face_writes_probabilities_and_window_coverage(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "src.pipeline.video_processor.FaceLandmarkerRunner",
        FakeLandmarkerRunner,
    )
    source = tmp_path / "detected.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 120))
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    result = process_video(
        source,
        landmarker_path="unused.task",
        model_path="models/attentiveness_pipeline.joblib",
        settings=load_settings(),
        output_video=tmp_path / "annotated.mp4",
        output_csv=tmp_path / "predictions.csv",
        output_manifest=tmp_path / "manifest.json",
    )
    predictions = pd.read_csv(result.output_csv)
    assert result.manifest["prediction_count"] > 0
    assert predictions["attentive_probability"].notna().all()
    assert predictions["window_coverage"].notna().all()
    assert predictions["temporary_face_id"].str.startswith("Face ").all()
    assert predictions["confidence"].notna().all()
    window_summary = pd.read_csv(result.window_summary_csv)
    assert window_summary["attentive_percentage"].notna().all()
    assert {
        "face_observations",
        "attentive_observations",
        "inattentive_observations",
        "uncertain_observations",
        "reliable_observations",
        "frames_sampled",
        "frames_with_usable_faces",
        "frames_without_usable_faces",
    }.issubset(window_summary.columns)
    assert (
        window_summary["reliable_observations"]
        == window_summary["attentive_observations"]
        + window_summary["inattentive_observations"]
    ).all()
    assert pd.read_csv(result.face_summary_csv)["temporary_face_id"].str.startswith("Face ").all()
    assert set(predictions["prediction"]).issubset({"Attentive", "Inattentive", "Uncertain"})
