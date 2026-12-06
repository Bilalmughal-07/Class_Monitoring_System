"""Offline recorded-video inference pipeline and reporting artifacts."""

from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from typing import Any, Callable

import av
import cv2
import joblib
import pandas as pd

from src.analytics.aggregator import aggregate_predictions
from src.analytics.tracking import FaceTracker
from src.config import Settings
from src.data.feature_contract import MODEL_FEATURE_NAMES
from src.ml.predict import classify_probability_with_reason
from src.vision.feature_extractor import extract_frame_features
from src.vision.landmarker import (
    FaceLandmarkerRunner,
    HandLandmarkerRunner,
    ObjectDetectorRunner,
)
from src.vision.quality import DEFAULT_MIN_SHARPNESS

PREDICTION_COLUMNS = [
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

WINDOW_COLUMNS = [
    "window_id",
    "start_time_seconds",
    "end_time_seconds",
    "start_time",
    "end_time",
    "face_observations",
    "attentive_observations",
    "inattentive_observations",
    "uncertain_observations",
    "reliable_observations",
    "average_visible_faces",
    "frames_sampled",
    "frames_with_usable_faces",
    "frames_without_usable_faces",
    "frames_with_no_usable_face_percentage",
    "attentive_percentage",
    "inattentive_percentage",
    "uncertain_percentage",
    "prediction_coverage",
    "attentive_rate_reliable_only",
    "average_confidence",
    "average_face_quality_score",
]

FACE_COLUMNS = [
    "temporary_face_id",
    "visible_duration_seconds",
    "observations",
    "attentive_percentage",
    "inattentive_percentage",
    "uncertain_percentage",
    "average_confidence",
    "average_face_quality_score",
    "reliable_predictions",
]


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float
    creation_time: datetime | None


def _parse_creation_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def read_video_creation_time(input_path: str | Path) -> datetime | None:
    """Read an embedded recording creation timestamp, if the container provides one."""

    try:
        with av.open(str(input_path)) as container:
            metadata = dict(container.metadata)
            for stream in container.streams.video:
                metadata.update(stream.metadata)
    except av.error.FFmpegError:
        return None
    creation_time = next(
        (
            value
            for key, value in metadata.items()
            if str(key).casefold() == "creation_time"
        ),
        None,
    )
    return _parse_creation_time(str(creation_time) if creation_time is not None else None)


@dataclass(frozen=True)
class VideoProcessResult:
    records: list[dict]
    manifest: dict
    output_video: Path
    preview_image: Path
    output_csv: Path
    output_manifest: Path
    window_summary_csv: Path
    face_summary_csv: Path
    summary_json: Path
    frame_stats: list[dict]


def read_video_metadata(input_path: str | Path) -> VideoMetadata:
    """Read metadata without decoding the complete video."""

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        if fps <= 0:
            fps = 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration_seconds = frame_count / fps if frame_count else 0.0
        return VideoMetadata(
            fps,
            frame_count,
            width,
            height,
            duration_seconds,
            read_video_creation_time(input_path),
        )
    finally:
        capture.release()


def _color(prediction: str) -> tuple[int, int, int]:
    return {
        "Attentive": (60, 180, 75),
        "Inattentive": (40, 40, 220),
        "Uncertain": (0, 165, 255),
    }[prediction]


def _window_id(timestamp_ms: int, window_seconds: float) -> int:
    return int((timestamp_ms / 1000) // window_seconds)


def _timestamp(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    minutes, remainder = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours:02d}:{minutes:02d}:{remainder:02d}" if hours else f"{minutes:02d}:{remainder:02d}"
    )


def _safe_mean(values: list[float]) -> float | None:
    return float(fmean(values)) if values else None


def _intersection_over_union(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    left_x, left_y, left_w, left_h = left
    right_x, right_y, right_w, right_h = right
    x1 = max(left_x, right_x)
    y1 = max(left_y, right_y)
    x2 = min(left_x + left_w, right_x + right_w)
    y2 = min(left_y + left_h, right_y + right_h)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left_w * left_h + right_w * right_h - intersection
    return intersection / union if union > 0 else 0.0


def _assign_temporary_face_ids(
    observations: list[dict[str, Any]],
    active_tracks: dict[int, dict[str, Any]],
    *,
    timestamp_ms: int,
    next_track_id: int,
    track_timeout_ms: int,
) -> tuple[int, dict[int, dict[str, Any]]]:
    """Match nearby boxes only inside this uploaded video and run."""

    candidate_pairs: list[tuple[float, int, int]] = []
    for observation_index, observation in enumerate(observations):
        bbox = tuple(observation["bbox"])
        for track_id, track in active_tracks.items():
            if timestamp_ms - int(track["timestamp_ms"]) <= track_timeout_ms:
                candidate_pairs.append(
                    (
                        _intersection_over_union(bbox, tuple(track["bbox"])),
                        track_id,
                        observation_index,
                    )
                )
    candidate_pairs.sort(reverse=True)
    assigned_tracks: set[int] = set()
    assigned_observations: set[int] = set()
    assignments: dict[int, int] = {}
    for overlap, track_id, observation_index in candidate_pairs:
        if (
            overlap < 0.20
            or track_id in assigned_tracks
            or observation_index in assigned_observations
        ):
            continue
        assigned_tracks.add(track_id)
        assigned_observations.add(observation_index)
        assignments[observation_index] = track_id

    for observation_index in range(len(observations)):
        if observation_index not in assignments:
            assignments[observation_index] = next_track_id
            next_track_id += 1

    updated_tracks: dict[int, dict[str, Any]] = {}
    for observation_index, observation in enumerate(observations):
        track_id = assignments[observation_index]
        updated_tracks[track_id] = {
            "bbox": tuple(observation["bbox"]),
            "timestamp_ms": timestamp_ms,
        }
        observation["temporary_face_id"] = f"Face {track_id}"
        observation["temporary_face_index"] = track_id
    return next_track_id, updated_tracks


def _add_window_metrics(records: list[dict]) -> None:
    """Attach reliable-only rates so every exported row has aggregation context."""

    by_window: dict[int, list[dict]] = {}
    for record in records:
        by_window.setdefault(int(record["window_id"]), []).append(record)
    for window_records in by_window.values():
        detected = len(window_records)
        attentive = sum(record["prediction"] == "Attentive" for record in window_records)
        inattentive = sum(record["prediction"] == "Inattentive" for record in window_records)
        uncertain = sum(record["prediction"] == "Uncertain" for record in window_records)
        valid = attentive + inattentive
        attentive_rate = 100 * attentive / valid if valid else None
        inattentive_rate = 100 * inattentive / valid if valid else None
        uncertain_rate = 100 * uncertain / detected if detected else None
        coverage = 100 * valid / detected if detected else None
        for record in window_records:
            record.update(
                {
                    "window_attentive_rate": attentive_rate,
                    "window_inattentive_rate": inattentive_rate,
                    "window_uncertain_rate": uncertain_rate,
                    "window_coverage": coverage,
                }
            )


def _build_window_summary(
    records: list[dict],
    frame_stats: list[dict],
    *,
    window_seconds: float,
    duration_seconds: float,
) -> list[dict]:
    by_window: dict[int, list[dict]] = {}
    for record in records:
        by_window.setdefault(int(record["window_id"]), []).append(record)
    frames_by_window: dict[int, list[dict]] = {}
    for frame in frame_stats:
        frames_by_window.setdefault(int(frame["window_id"]), []).append(frame)

    rows: list[dict] = []
    for window_id in sorted(set(by_window) | set(frames_by_window)):
        window_records = by_window.get(window_id, [])
        window_frames = frames_by_window.get(window_id, [])
        detected = len(window_records)
        attentive = sum(record["prediction"] == "Attentive" for record in window_records)
        inattentive = sum(record["prediction"] == "Inattentive" for record in window_records)
        uncertain = sum(record["prediction"] == "Uncertain" for record in window_records)
        reliable = attentive + inattentive
        start = window_id * window_seconds
        end = (
            min(duration_seconds, start + window_seconds)
            if duration_seconds
            else start + window_seconds
        )
        quality_values = [float(record["quality_score"]) for record in window_records]
        usable_frames = sum(frame["usable_faces"] > 0 for frame in window_frames)
        confidence_values = [
            float(record["confidence"])
            for record in window_records
            if record["confidence"] is not None
        ]
        rows.append(
            {
                "window_id": window_id,
                "start_time_seconds": start,
                "end_time_seconds": end,
                "start_time": _timestamp(start),
                "end_time": _timestamp(end),
                "face_observations": detected,
                "attentive_observations": attentive,
                "inattentive_observations": inattentive,
                "uncertain_observations": uncertain,
                "reliable_observations": reliable,
                "average_visible_faces": _safe_mean(
                    [float(frame["visible_faces"]) for frame in window_frames]
                ),
                "frames_sampled": len(window_frames),
                "frames_with_usable_faces": usable_frames,
                "frames_without_usable_faces": len(window_frames) - usable_frames,
                "frames_with_no_usable_face_percentage": (
                    100
                    * sum(frame["usable_faces"] == 0 for frame in window_frames)
                    / len(window_frames)
                    if window_frames
                    else None
                ),
                "attentive_percentage": 100 * attentive / detected if detected else None,
                "inattentive_percentage": 100 * inattentive / detected if detected else None,
                "uncertain_percentage": 100 * uncertain / detected if detected else None,
                "prediction_coverage": 100 * reliable / detected if detected else None,
                "attentive_rate_reliable_only": 100 * attentive / reliable if reliable else None,
                "average_confidence": _safe_mean(confidence_values),
                "average_face_quality_score": _safe_mean(quality_values),
            }
        )
    return rows


def _build_face_summary(
    records: list[dict],
    *,
    frame_sampling_fps: float,
) -> list[dict]:
    by_face: dict[str, list[dict]] = {}
    for record in records:
        by_face.setdefault(str(record["temporary_face_id"]), []).append(record)
    rows: list[dict] = []
    for face_id in sorted(by_face, key=lambda value: int(value.split()[-1])):
        face_records = by_face[face_id]
        detected = len(face_records)
        attentive = sum(record["prediction"] == "Attentive" for record in face_records)
        inattentive = sum(record["prediction"] == "Inattentive" for record in face_records)
        uncertain = sum(record["prediction"] == "Uncertain" for record in face_records)
        confidence_values = [
            float(record["confidence"])
            for record in face_records
            if record["confidence"] is not None
        ]
        rows.append(
            {
                "temporary_face_id": face_id,
                "visible_duration_seconds": detected / frame_sampling_fps,
                "observations": detected,
                "attentive_percentage": 100 * attentive / detected,
                "inattentive_percentage": 100 * inattentive / detected,
                "uncertain_percentage": 100 * uncertain / detected,
                "average_confidence": _safe_mean(confidence_values),
                "average_face_quality_score": _safe_mean(
                    [float(record["quality_score"]) for record in face_records]
                ),
                "reliable_predictions": attentive + inattentive,
            }
        )
    return rows


def _build_overall_summary(
    *,
    input_file: Path,
    metadata: VideoMetadata,
    processed_frames: int,
    sampled_frames: int,
    frame_sampling_fps: float,
    detected_faces: int,
    aggregate: Any,
    frame_stats: list[dict],
    window_rows: list[dict],
    face_rows: list[dict],
) -> dict:
    face_quality_values = [
        row["average_face_quality_score"]
        for row in face_rows
        if row["average_face_quality_score"] is not None
    ]
    coverage_windows = [row for row in window_rows if row["prediction_coverage"] is not None]
    average_visible_faces = _safe_mean([float(frame["visible_faces"]) for frame in frame_stats])
    total_observations = aggregate.detected
    all_attentive = 100 * aggregate.attentive / total_observations if total_observations else None
    all_inattentive = (
        100 * aggregate.inattentive / total_observations if total_observations else None
    )
    all_uncertain = 100 * aggregate.uncertain / total_observations if total_observations else None
    return {
        "video_name": input_file.name,
        "video_duration_seconds": metadata.duration_seconds,
        "resolution": {"width": metadata.width, "height": metadata.height},
        "frame_rate_fps": metadata.fps,
        "frames_processed": processed_frames,
        "processing_rate_fps": processed_frames / metadata.duration_seconds
        if metadata.duration_seconds
        else None,
        "sampling_rate_fps": frame_sampling_fps,
        "average_visible_faces": average_visible_faces,
        "maximum_visible_faces": max(
            [int(frame["visible_faces"]) for frame in frame_stats], default=0
        ),
        "temporary_face_tracks_observed": len(face_rows),
        "total_face_detections": detected_faces,
        "average_face_quality_score": _safe_mean([float(value) for value in face_quality_values]),
        "frames_with_no_usable_face_percentage": (
            100 * sum(frame["usable_faces"] == 0 for frame in frame_stats) / sampled_frames
            if sampled_frames
            else None
        ),
        "frames_with_multiple_faces_percentage": (
            100 * sum(frame["visible_faces"] > 1 for frame in frame_stats) / sampled_frames
            if sampled_frames
            else None
        ),
        "attentive_percentage_all_observations": all_attentive,
        "inattentive_percentage_all_observations": all_inattentive,
        "uncertain_percentage_all_observations": all_uncertain,
        "prediction_coverage": aggregate.coverage,
        "attentive_rate_reliable_only": aggregate.attentive_rate,
        "inattentive_rate_reliable_only": aggregate.inattentive_rate,
        "reliable_predictions": aggregate.valid_predictions,
        "uncertain_predictions": aggregate.uncertain,
        "lowest_coverage_window": min(
            coverage_windows,
            key=lambda row: row["prediction_coverage"],
            default=None,
        ),
        "highest_coverage_window": max(
            coverage_windows,
            key=lambda row: row["prediction_coverage"],
            default=None,
        ),
        "audio_preserved": False,
        "privacy": {
            "identity_tracking": False,
            "face_recognition": False,
            "temporary_labels_scope": "current uploaded video only",
        },
        "warnings": [
            "Attentiveness is an observable visual-behavior proxy, not proof "
            "of internal attention.",
            "Temporary face labels do not identify students or represent unique student counts.",
            "Audio was not preserved by the OpenCV MP4 writer used for this run.",
        ],
    }


def _draw_annotation(frame: Any, annotation: dict[str, Any], width: int, height: int) -> None:
    x, y, box_w, box_h = annotation["bbox"]
    p1 = (int(x * width), int(y * height))
    p2 = (int((x + box_w) * width), int((y + box_h) * height))
    color = _color(annotation["prediction"])
    cv2.rectangle(frame, p1, p2, color, 2)
    confidence = annotation["confidence"]
    confidence_text = (
        f"Confidence: {float(confidence) * 100:.0f}%"
        if confidence is not None
        else "Confidence: N/A"
    )
    lines = [annotation["temporary_face_id"], annotation["prediction"], confidence_text]
    if annotation["uncertain_reason"]:
        lines.append(f"Reason: {annotation['uncertain_reason']}")
    line_height = 18
    text_x = max(4, p1[0])
    text_y = max(line_height, p1[1] - 8)
    for offset, line in enumerate(reversed(lines)):
        cv2.putText(
            frame,
            line,
            (text_x, max(line_height, text_y - offset * line_height)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )


def _resolve_optional_model(
    explicit_path: str | Path | None,
    face_landmarker_path: str | Path,
    default_filename: str,
) -> Path | None:
    """Resolve optional sibling MediaPipe task/tflite models when present on disk."""
    if explicit_path is not None:
        candidate = Path(explicit_path)
        return candidate if candidate.exists() else None
    sibling = Path(face_landmarker_path).with_name(default_filename)
    return sibling if sibling.exists() else None


def process_video(
    input_path: str | Path,
    *,
    landmarker_path: str | Path,
    model_path: str | Path,
    settings: Settings,
    output_video: str | Path,
    output_csv: str | Path,
    output_manifest: str | Path,
    hand_landmarker_path: str | Path | None = None,
    object_detector_path: str | Path | None = None,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
    progress_callback: Callable[[float], None] | None = None,
) -> VideoProcessResult:
    """Process a complete video without persisting identity across runs."""

    input_file = Path(input_path)
    video_file = Path(output_video)
    csv_file = Path(output_csv)
    manifest_file = Path(output_manifest)
    window_csv_file = csv_file.with_name("window_summary.csv")
    face_csv_file = csv_file.with_name("face_summary.csv")
    summary_file = manifest_file.with_name("summary.json")
    video_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)
    model_feature_names = tuple(str(name) for name in getattr(model, "feature_names_in_", ()))
    if model_feature_names and model_feature_names != MODEL_FEATURE_NAMES:
        raise ValueError(
            "Saved model feature schema does not match runtime contract. "
            "Retrain the model or call ensure_system_assets()."
        )
    resolved_hand = _resolve_optional_model(
        hand_landmarker_path, landmarker_path, "hand_landmarker.task"
    )
    resolved_obj = _resolve_optional_model(
        object_detector_path, landmarker_path, "efficientdet_lite0.tflite"
    )
    metadata = read_video_metadata(input_file)
    sample_every = max(1, round(metadata.fps / settings.runtime.frame_sampling_fps))
    frame_rate = Fraction(str(metadata.fps)).limit_denominator(100_000)
    output_width = metadata.width + metadata.width % 2
    output_height = metadata.height + metadata.height % 2
    container = av.open(
        str(video_file),
        mode="w",
        format="mp4",
        options={"movflags": "faststart"},
    )
    stream = container.add_stream("libx264", rate=frame_rate)
    stream.width = output_width
    stream.height = output_height
    stream.pix_fmt = "yuv420p"
    stream.options = {"preset": "medium", "crf": "23"}
    capture = cv2.VideoCapture(str(input_file))

    records: list[dict] = []
    frame_stats: list[dict] = []
    processed_frames = 0
    sampled_frames = 0
    detected_faces = 0
    last_annotations: list[dict] = []
    track_timeout_ms = max(1500, int(3000 / settings.runtime.frame_sampling_fps))
    tracker = FaceTracker(track_timeout_ms=track_timeout_ms)

    try:
        with ExitStack() as stack:
            landmarker = stack.enter_context(FaceLandmarkerRunner(landmarker_path))
            hand_landmarker = (
                stack.enter_context(HandLandmarkerRunner(resolved_hand))
                if resolved_hand is not None
                else None
            )
            object_detector = (
                stack.enter_context(ObjectDetectorRunner(resolved_obj))
                if resolved_obj is not None
                else None
            )
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index = processed_frames
                timestamp_ms = int(round(frame_index * 1000 / metadata.fps))
                if frame_index % sample_every == 0:
                    sampled_frames += 1
                    extract_kwargs: dict[str, Any] = {}
                    if hand_landmarker is not None:
                        extract_kwargs["hand_landmarker"] = hand_landmarker
                    if object_detector is not None:
                        extract_kwargs["object_detector"] = object_detector
                    observations = extract_frame_features(
                        frame,
                        timestamp_ms=timestamp_ms,
                        landmarker=landmarker,
                        min_sharpness=min_sharpness,
                        **extract_kwargs,
                    )
                    tracker.assign_tracks(observations, timestamp_ms=timestamp_ms)
                    last_annotations = []
                    detected_faces += len(observations)
                    usable_faces = sum(
                        observation["features"] is not None for observation in observations
                    )
                    frame_stats.append(
                        {
                            "timestamp_ms": timestamp_ms,
                            "window_id": _window_id(timestamp_ms, settings.runtime.window_seconds),
                            "visible_faces": len(observations),
                            "usable_faces": usable_faces,
                        }
                    )
                    for observation in observations:
                        prediction = "Uncertain"
                        attentive_probability = None
                        inattentive_probability = None
                        confidence = None
                        uncertain_reason = observation["quality_reason"]
                        features = observation["features"]
                        track = tracker.update_track_behavior(
                            observation, timestamp_ms=timestamp_ms
                        )
                        if features is not None:
                            calibrated_features = tracker.get_calibrated_features(
                                features, track.track_id
                            )
                            model_frame = pd.DataFrame(
                                [calibrated_features], columns=MODEL_FEATURE_NAMES
                            )
                            probabilities = model.predict_proba(model_frame)[0]
                            classes = list(model.classes_)
                            raw_attentive = float(probabilities[classes.index(0)])
                            attentive_probability = tracker.smooth_probability(
                                track.track_id, raw_attentive
                            )
                            inattentive_probability = float(1.0 - attentive_probability)
                            pose = observation.get("head_pose") or {}
                            prediction, confidence, uncertain_reason = (
                                classify_probability_with_reason(
                                    attentive_probability,
                                    quality_score=observation["quality_score"],
                                    confidence_threshold=settings.runtime.confidence_threshold,
                                    min_quality_score=settings.runtime.min_quality_score,
                                    ear=observation.get("ear"),
                                    head_yaw=pose.get("yaw"),
                                    head_pitch=pose.get("pitch"),
                                    iris_gaze=observation.get("iris_gaze"),
                                    iris_gaze_v=observation.get("iris_gaze_v"),
                                    eye_closed_duration_ms=track.closed_duration_ms,
                                    is_blinking=track.is_blinking,
                                    is_drowsy=track.is_drowsy,
                                    previous_prediction=track.last_prediction,
                                    baseline_yaw=track.baseline_yaw,
                                    baseline_pitch=track.baseline_pitch,
                                    phone_present=bool(observation.get("phone_present", False)),
                                    phone_conf=float(observation.get("phone_conf", 0.0)),
                                )
                            )
                            tracker.record_prediction(track.track_id, prediction, confidence)
                        elif not uncertain_reason:
                            uncertain_reason = "Face not detected reliably"
                        face_id = observation["temporary_face_id"]
                        bbox_x, bbox_y, bbox_width, bbox_height = observation["bbox"]
                        record = {
                            "video_name": input_file.name,
                            "timestamp_ms": timestamp_ms,
                            "window_id": _window_id(timestamp_ms, settings.runtime.window_seconds),
                            "temporary_face_id": face_id,
                            "temporary_face_index": observation["temporary_face_index"],
                            "bbox_x": bbox_x,
                            "bbox_y": bbox_y,
                            "bbox_width": bbox_width,
                            "bbox_height": bbox_height,
                            "attentive_probability": attentive_probability,
                            "inattentive_probability": inattentive_probability,
                            "confidence": confidence,
                            "prediction": prediction,
                            "quality_score": observation["quality_score"],
                            "sharpness": observation.get("sharpness"),
                            "raw_sharpness": observation.get("raw_sharpness"),
                            "quality_reason": observation["quality_reason"],
                            "uncertain_reason": uncertain_reason,
                            "included_in_aggregate": prediction != "Uncertain",
                            "accepted_for_aggregation": prediction != "Uncertain",
                        }
                        records.append(record)
                        last_annotations.append({**record, "bbox": observation["bbox"]})

                for annotation in last_annotations:
                    _draw_annotation(frame, annotation, metadata.width, metadata.height)
                if frame.shape[1] != output_width or frame.shape[0] != output_height:
                    frame = cv2.copyMakeBorder(
                        frame,
                        0,
                        output_height - frame.shape[0],
                        0,
                        output_width - frame.shape[1],
                        cv2.BORDER_REPLICATE,
                    )
                video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
                video_frame.pts = processed_frames
                video_frame.time_base = Fraction(1, 1) / frame_rate
                for packet in stream.encode(video_frame):
                    container.mux(packet)
                processed_frames += 1
                if progress_callback and metadata.frame_count:
                    progress_callback(min(1.0, processed_frames / metadata.frame_count))
        for packet in stream.encode():
            container.mux(packet)
    finally:
        capture.release()
        container.close()

    preview_image = video_file.with_name("preview.png")
    preview_capture = cv2.VideoCapture(str(video_file))
    preview_ok, preview_frame = preview_capture.read()
    preview_capture.release()
    if preview_ok:
        cv2.imwrite(str(preview_image), preview_frame)

    _add_window_metrics(records)
    aggregate = aggregate_predictions(records)
    window_rows = _build_window_summary(
        records,
        frame_stats,
        window_seconds=settings.runtime.window_seconds,
        duration_seconds=metadata.duration_seconds,
    )
    face_rows = _build_face_summary(
        records,
        frame_sampling_fps=settings.runtime.frame_sampling_fps,
    )
    summary = _build_overall_summary(
        input_file=input_file,
        metadata=metadata,
        processed_frames=processed_frames,
        sampled_frames=sampled_frames,
        frame_sampling_fps=settings.runtime.frame_sampling_fps,
        detected_faces=detected_faces,
        aggregate=aggregate,
        frame_stats=frame_stats,
        window_rows=window_rows,
        face_rows=face_rows,
    )
    manifest = {
        "input_file": input_file.name,
        "fps": metadata.fps,
        "frame_count": metadata.frame_count,
        "duration_seconds": metadata.duration_seconds,
        "width": metadata.width,
        "height": metadata.height,
        "processed_frames": processed_frames,
        "sampled_frames": sampled_frames,
        "frame_sampling_fps": settings.runtime.frame_sampling_fps,
        "detected_faces": detected_faces,
        "prediction_count": len(records),
        "output_duration_seconds": processed_frames / metadata.fps if metadata.fps else None,
        "output_resolution": {"width": metadata.width, "height": metadata.height},
        "audio_preserved": False,
        "aggregate": {
            "attentive": aggregate.attentive,
            "inattentive": aggregate.inattentive,
            "uncertain": aggregate.uncertain,
            "valid_predictions": aggregate.valid_predictions,
            "attentive_rate": aggregate.attentive_rate,
            "inattentive_rate": aggregate.inattentive_rate,
            "coverage": aggregate.coverage,
            "attentive_percentage_all_observations": summary[
                "attentive_percentage_all_observations"
            ],
            "inattentive_percentage_all_observations": summary[
                "inattentive_percentage_all_observations"
            ],
            "uncertain_percentage_all_observations": summary[
                "uncertain_percentage_all_observations"
            ],
        },
        "privacy": {
            "identity_tracking": False,
            "face_recognition": False,
            "persisted_fields": ["temporary_face_id", "timestamp_ms"],
        },
        "artifacts": {
            "predictions_csv": csv_file.name,
            "window_summary_csv": window_csv_file.name,
            "face_summary_csv": face_csv_file.name,
            "summary_json": summary_file.name,
        },
    }
    pd.DataFrame(records, columns=PREDICTION_COLUMNS).to_csv(csv_file, index=False)
    pd.DataFrame(window_rows, columns=WINDOW_COLUMNS).to_csv(window_csv_file, index=False)
    pd.DataFrame(face_rows, columns=FACE_COLUMNS).to_csv(face_csv_file, index=False)
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return VideoProcessResult(
        records,
        manifest,
        video_file,
        preview_image,
        csv_file,
        manifest_file,
        window_csv_file,
        face_csv_file,
        summary_file,
        frame_stats,
    )
