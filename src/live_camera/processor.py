"""Anonymous real-time webcam analysis with bounded, latest-frame processing."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Event, RLock, Thread, current_thread
from time import monotonic
from typing import Any

import av
import cv2
import joblib
import pandas as pd

try:
    from streamlit_webrtc import VideoProcessorBase
except ModuleNotFoundError:  # pragma: no cover - exercised only before dependency install

    class VideoProcessorBase:  # type: ignore[no-redef]
        """Test-time fallback so non-WebRTC modules remain importable."""

        pass


from src.analytics.aggregator import PREDICTIONS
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


@dataclass(frozen=True)
class LiveSnapshot:
    """Thread-safe performance and prediction values exposed to Streamlit."""

    frames_received: int
    frames_processed: int
    detected_faces: int
    attentive: int
    inattentive: int
    uncertain: int
    coverage: float | None
    attentive_percentage: float | None
    inattentive_percentage: float | None
    uncertain_percentage: float | None
    mean_face_sharpness: float | None
    sharpness_samples: int
    low_sharpness_percentage: float | None
    incoming_fps: float | None
    inference_fps: float | None
    average_latency_ms: float | None
    skipped_frames: int
    dropped_frames: int
    result_age_ms: float | None
    error: str | None

    @property
    def fps(self) -> float | None:
        """Backward-compatible alias for the inference rate."""

        return self.inference_fps


class LiveStats:
    """Lock-protected live accumulator for predictions and throughput metrics."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._counts: Counter[str] = Counter()
        self._frames_received = 0
        self._frames_processed = 0
        self._detected_faces = 0
        self._skipped_frames = 0
        self._dropped_frames = 0
        self._total_latency_ms = 0.0
        self._latency_samples = 0
        self._sharpness_total = 0.0
        self._sharpness_samples = 0
        self._low_sharpness_faces = 0
        self._started_at = monotonic()
        self._last_inference_at: float | None = None
        self._error: str | None = None

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._frames_received = 0
            self._frames_processed = 0
            self._detected_faces = 0
            self._skipped_frames = 0
            self._dropped_frames = 0
            self._total_latency_ms = 0.0
            self._latency_samples = 0
            self._sharpness_total = 0.0
            self._sharpness_samples = 0
            self._low_sharpness_faces = 0
            self._started_at = monotonic()
            self._last_inference_at = None
            self._error = None

    def record_error(self, error: str) -> None:
        with self._lock:
            if self._error is None:
                self._error = error

    def record_incoming_frame(self) -> None:
        with self._lock:
            self._frames_received += 1

    def record_skipped_frame(self) -> None:
        with self._lock:
            self._skipped_frames += 1

    def record_dropped_frame(self, count: int = 1) -> None:
        with self._lock:
            self._dropped_frames += max(0, int(count))

    def record_inference(
        self,
        detected_faces: int,
        predictions: list[str],
        latency_ms: float,
        *,
        sharpness_values: list[float | None] | None = None,
        low_sharpness_faces: int = 0,
    ) -> None:
        if any(prediction not in PREDICTIONS for prediction in predictions):
            raise ValueError("Live statistics received an unsupported prediction class")
        observed_sharpness = [
            float(value)
            for value in (sharpness_values or [])
            if value is not None and isfinite(float(value))
        ]
        with self._lock:
            self._frames_processed += 1
            self._detected_faces += int(detected_faces)
            self._counts.update(predictions)
            self._total_latency_ms += max(0.0, float(latency_ms))
            self._latency_samples += 1
            self._sharpness_total += sum(observed_sharpness)
            self._sharpness_samples += len(observed_sharpness)
            self._low_sharpness_faces += max(0, int(low_sharpness_faces))
            self._last_inference_at = monotonic()

    def record_frame(self, detected_faces: int, predictions: list[str]) -> None:
        """Backward-compatible helper for tests and non-WebRTC callers."""

        self.record_incoming_frame()
        self.record_inference(detected_faces, predictions, latency_ms=0.0)

    def snapshot(self) -> LiveSnapshot:
        with self._lock:
            attentive = self._counts["Attentive"]
            inattentive = self._counts["Inattentive"]
            uncertain = self._counts["Uncertain"]
            detected = attentive + inattentive + uncertain
            reliable = attentive + inattentive
            elapsed = max(monotonic() - self._started_at, 1e-9)
            result_age_ms = (
                (monotonic() - self._last_inference_at) * 1000
                if self._last_inference_at is not None
                else None
            )
            return LiveSnapshot(
                frames_received=self._frames_received,
                frames_processed=self._frames_processed,
                detected_faces=self._detected_faces,
                attentive=attentive,
                inattentive=inattentive,
                uncertain=uncertain,
                coverage=100 * reliable / detected if detected else None,
                attentive_percentage=100 * attentive / detected if detected else None,
                inattentive_percentage=100 * inattentive / detected if detected else None,
                uncertain_percentage=100 * uncertain / detected if detected else None,
                mean_face_sharpness=(
                    self._sharpness_total / self._sharpness_samples
                    if self._sharpness_samples
                    else None
                ),
                sharpness_samples=self._sharpness_samples,
                low_sharpness_percentage=(
                    100 * self._low_sharpness_faces / self._detected_faces
                    if self._detected_faces
                    else None
                ),
                incoming_fps=self._frames_received / elapsed,
                inference_fps=self._frames_processed / elapsed,
                average_latency_ms=(
                    self._total_latency_ms / self._latency_samples
                    if self._latency_samples
                    else None
                ),
                skipped_frames=self._skipped_frames,
                dropped_frames=self._dropped_frames,
                result_age_ms=result_age_ms,
                error=self._error,
            )


class LiveRecordingState:
    """Thread-safe optional MP4 writer shared by the page and WebRTC processor."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._enabled = False
        self._stopped = False
        self._output_path: Path | None = None
        self._writer: cv2.VideoWriter | None = None
        self._frames_written = 0
        self._recording_fps = 5.0
        self._last_write_at = 0.0
        self._completed_path: Path | None = None
        self._error: str | None = None

    def configure(self, *, enabled: bool, output_path: str | Path, recording_fps: float) -> None:
        with self._lock:
            if self._writer is not None or (self._stopped and self._completed_path is not None):
                return
            self._enabled = bool(enabled)
            self._stopped = False
            self._output_path = Path(output_path)
            self._recording_fps = float(recording_fps)
            self._last_write_at = 0.0
            self._completed_path = None
            self._error = None

    def write(self, frame: Any, recording_fps: float) -> None:
        with self._lock:
            if not self._enabled or self._stopped or self._output_path is None:
                return
            now = monotonic()
            target_fps = float(recording_fps or self._recording_fps)
            if self._last_write_at and now - self._last_write_at < 1.0 / target_fps:
                return
            if self._writer is None:
                height, width = frame.shape[:2]
                self._output_path.parent.mkdir(parents=True, exist_ok=True)
                self._writer = cv2.VideoWriter(
                    str(self._output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    target_fps,
                    (width, height),
                )
                if not self._writer.isOpened():
                    self._error = "Could not create the annotated live recording."
                    self._writer.release()
                    self._writer = None
                    return
            self._writer.write(frame)
            self._frames_written += 1
            self._last_write_at = now

    def stop(self) -> Path | None:
        with self._lock:
            self._stopped = True
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            if self._frames_written and self._output_path and self._output_path.exists():
                self._completed_path = self._output_path
            return self._completed_path

    def reset(self) -> None:
        self.stop()
        with self._lock:
            self._enabled = False
            self._output_path = None
            self._frames_written = 0
            self._last_write_at = 0.0
            self._completed_path = None
            self._error = None

    @property
    def completed_path(self) -> Path | None:
        with self._lock:
            return self._completed_path

    @property
    def frames_written(self) -> int:
        with self._lock:
            return self._frames_written

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error


def _attentive_probability(model: Any, features: dict[str, float]) -> float:
    """Return P(Attentive) using the model feature schema."""

    frame = pd.DataFrame([features], columns=MODEL_FEATURE_NAMES)
    probabilities = model.predict_proba(frame)[0]
    classes = list(getattr(model, "classes_", []))
    if not classes and hasattr(model, "named_steps"):
        final_estimator = model.named_steps.get("model")
        classes = list(getattr(final_estimator, "classes_", []))
    if 0 not in classes:
        raise ValueError("The saved model does not expose class 0 as Attentive")
    return float(probabilities[classes.index(0)])


def _resize_for_inference(image: Any, max_width: int) -> Any:
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / width
    return cv2.resize(image, (max_width, max(1, int(round(height * scale)))))


def _draw_live_annotation(frame: Any, annotation: dict[str, Any], width: int, height: int) -> None:
    """Draw one compact label so the live path stays cheap."""

    x, y, box_width, box_height = annotation["bbox"]
    p1 = (int(x * width), int(y * height))
    p2 = (int((x + box_width) * width), int((y + box_height) * height))
    prediction = annotation["prediction"]
    color = {
        "Attentive": (60, 180, 75),
        "Inattentive": (40, 40, 220),
        "Uncertain": (0, 165, 255),
    }[prediction]
    confidence = annotation["confidence"]
    confidence_text = f"{float(confidence) * 100:.0f}%" if confidence is not None else "N/A"
    label = f"{annotation['temporary_face_id']}: {prediction} {confidence_text}"
    cv2.rectangle(frame, p1, p2, color, 2)
    cv2.putText(
        frame,
        label,
        (max(4, p1[0]), max(20, p1[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
        cv2.LINE_AA,
    )


class LiveCameraProcessor(VideoProcessorBase):
    """Process latest frames asynchronously with optional recording.

    ``recv`` only captures, replaces the single pending frame, and returns the
    most recent annotated result.  A worker owns MediaPipe and model inference,
    so a slow inference never blocks the camera output or builds a stale queue.
    """

    def __init__(
        self,
        *,
        landmarker_path: str | Path,
        model_path: str | Path,
        settings: Settings,
        stats: LiveStats,
        recording: LiveRecordingState | None = None,
        hand_landmarker_path: str | Path | None = None,
        object_detector_path: str | Path | None = None,
        min_sharpness: float = DEFAULT_MIN_SHARPNESS,
    ) -> None:
        self.settings = settings
        self.stats = stats
        self.recording = recording
        self.min_sharpness = min_sharpness
        self.model = joblib.load(model_path)
        model_feature_names = tuple(
            str(name) for name in getattr(self.model, "feature_names_in_", ())
        )
        if model_feature_names and model_feature_names != MODEL_FEATURE_NAMES:
            raise ValueError(
                "Loaded model feature schema does not match the runtime model schema. "
                f"Expected {MODEL_FEATURE_NAMES}, received {model_feature_names}"
            )
        self.landmarker = FaceLandmarkerRunner(
            landmarker_path,
            num_faces=settings.live.max_faces,
        )
        self.landmarker.__enter__()

        resolved_hand = (
            Path(hand_landmarker_path)
            if hand_landmarker_path is not None
            else Path(landmarker_path).with_name("hand_landmarker.task")
        )
        self.hand_landmarker: HandLandmarkerRunner | None = None
        if resolved_hand.exists():
            self.hand_landmarker = HandLandmarkerRunner(
                resolved_hand,
                num_hands=min(8, max(2, settings.live.max_faces * 2)),
            )
            self.hand_landmarker.__enter__()

        resolved_obj = (
            Path(object_detector_path)
            if object_detector_path is not None
            else Path(landmarker_path).with_name("efficientdet_lite0.tflite")
        )
        self.object_detector: ObjectDetectorRunner | None = None
        if resolved_obj.exists():
            self.object_detector = ObjectDetectorRunner(resolved_obj)
            self.object_detector.__enter__()
        self.last_timestamp_ms = -1
        self.track_timeout_ms = max(1500, int(3000 / settings.live.inference_fps))
        self.tracker = FaceTracker(track_timeout_ms=self.track_timeout_ms)
        self.inference_interval = 1.0 / settings.live.inference_fps
        self.last_inference_started = 0.0
        self.last_inference_completed = 0.0
        self.last_annotations: list[dict[str, Any]] = []
        self._close_lock = RLock()
        self._annotations_lock = RLock()
        self._pending_lock = RLock()
        self._pending_frame: tuple[Any, int, float] | None = None
        self._worker_wakeup = Event()
        self._stop_event = Event()
        self._closed = False
        self._worker = Thread(
            target=self._inference_worker,
            name="live-camera-inference",
            daemon=True,
        )
        self._worker.start()

    def _inference_worker(self) -> None:
        """Consume only the newest pending frame at the configured rate."""

        while not self._stop_event.is_set():
            self._worker_wakeup.wait(0.1)
            self._worker_wakeup.clear()
            while not self._stop_event.is_set():
                with self._pending_lock:
                    pending = self._pending_frame
                if pending is None:
                    break

                now = monotonic()
                if self.last_inference_started:
                    remaining = self.inference_interval - (
                        now - self.last_inference_started
                    )
                    if remaining > 0 and self._stop_event.wait(remaining):
                        return

                with self._pending_lock:
                    pending = self._pending_frame
                    self._pending_frame = None
                if pending is None:
                    continue
                image, timestamp_ms, _received_at = pending
                started_at = monotonic()
                self.last_inference_started = started_at
                try:
                    self._run_inference(image, timestamp_ms, started_at)
                except Exception as exc:
                    with self._annotations_lock:
                        self.last_annotations = []
                    self.stats.record_error(f"{type(exc).__name__}: {exc}")

    def _feature_frame(self, observations: list[dict[str, Any]]) -> pd.DataFrame:
        """Build a strict contract-aligned DataFrame with neutral pose calibration."""

        rows: list[list[float]] = []
        for observation in observations:
            features = observation.get("features")
            if features is None:
                continue
            missing = [name for name in MODEL_FEATURE_NAMES if name not in features]
            if missing:
                raise ValueError(
                    "Runtime feature schema is missing required columns: "
                    f"{missing}. Expected exactly {MODEL_FEATURE_NAMES}"
                )

            t_id = int(observation.get("temporary_face_index", 0))
            calibrated = self.tracker.get_calibrated_features(features, t_id)
            rows.append([calibrated[name] for name in MODEL_FEATURE_NAMES])
        return pd.DataFrame(rows, columns=MODEL_FEATURE_NAMES)

    def _run_inference(self, image: Any, timestamp_ms: int, started_at: float) -> None:
        inference_image = _resize_for_inference(image, self.settings.live.display_width)
        extract_kwargs: dict[str, Any] = {}
        if self.hand_landmarker is not None:
            extract_kwargs["hand_landmarker"] = self.hand_landmarker
        if self.object_detector is not None:
            extract_kwargs["object_detector"] = self.object_detector
        observations = extract_frame_features(
            inference_image,
            timestamp_ms=timestamp_ms,
            landmarker=self.landmarker,
            min_sharpness=self.min_sharpness,
            **extract_kwargs,
        )
        self.tracker.assign_tracks(observations, timestamp_ms=timestamp_ms)

        for observation in observations:
            self.tracker.update_track_behavior(observation, timestamp_ms=timestamp_ms)

        valid_observations = [
            observation for observation in observations if observation["features"] is not None
        ]
        probability_rows: list[Any] = []
        if valid_observations:
            feature_frame = self._feature_frame(valid_observations)
            probability_rows = self.model.predict_proba(feature_frame)
        classes = list(getattr(self.model, "classes_", []))
        if not classes and hasattr(self.model, "named_steps"):
            final_estimator = self.model.named_steps.get("model")
            classes = list(getattr(final_estimator, "classes_", []))
        attentive_index = classes.index(0)
        inattentive_index = classes.index(1)
        probabilities_by_observation = {
            id(observation): probability_rows[index]
            for index, observation in enumerate(valid_observations)
        }

        predictions: list[str] = []
        annotations: list[dict[str, Any]] = []
        for observation in observations:
            probabilities = probabilities_by_observation.get(id(observation))
            confidence = None
            uncertain_reason = observation["quality_reason"]
            t_id = int(observation.get("temporary_face_index", 0))
            track = self.tracker.tracks.get(t_id)
            if probabilities is not None and track is not None:
                raw_attentive = float(probabilities[attentive_index])
                raw_inattentive = float(probabilities[inattentive_index])
                if abs(raw_attentive + raw_inattentive - 1.0) > 0.05:
                    raise ValueError("Live model probabilities are not binary")
                smoothed_probability = self.tracker.smooth_probability(t_id, raw_attentive)
                pose = observation.get("head_pose") or {}
                prediction, confidence, uncertain_reason = classify_probability_with_reason(
                    smoothed_probability,
                    quality_score=float(observation["quality_score"]),
                    confidence_threshold=self.settings.runtime.confidence_threshold,
                    min_quality_score=self.settings.runtime.min_quality_score,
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
                self.tracker.record_prediction(t_id, prediction, confidence)
            else:
                prediction = "Uncertain"
                uncertain_reason = uncertain_reason or "Face not detected reliably"
            predictions.append(prediction)
            annotations.append(
                {
                    "bbox": observation["bbox"],
                    "temporary_face_id": observation["temporary_face_id"],
                    "prediction": prediction,
                    "confidence": confidence,
                    "uncertain_reason": uncertain_reason,
                }
            )
        with self._annotations_lock:
            self.last_annotations = annotations
        self.last_inference_completed = monotonic()
        self.stats.record_inference(
            len(observations),
            predictions,
            latency_ms=(self.last_inference_completed - started_at) * 1000,
            sharpness_values=[observation.get("sharpness") for observation in observations],
            low_sharpness_faces=sum(
                observation.get("quality_reason") == "face_low_sharpness"
                for observation in observations
            ),
        )

    def recv(self, frame: Any) -> Any:
        """Return frames immediately while a worker processes the latest frame."""

        received_at = monotonic()
        self.stats.record_incoming_frame()
        try:
            image = frame.to_ndarray(format="bgr24")
        except Exception as exc:
            self.stats.record_error(f"{type(exc).__name__}: {exc}")
            return frame
        timestamp_ms = int(received_at * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        with self._pending_lock:
            if self._pending_frame is not None:
                self.stats.record_dropped_frame()
                self.stats.record_skipped_frame()
            self._pending_frame = (image, timestamp_ms, received_at)
        self._worker_wakeup.set()

        now = monotonic()
        result_age = now - self.last_inference_completed if self.last_inference_completed else 0.0
        with self._annotations_lock:
            annotations = list(self.last_annotations)
        if result_age > self.settings.live.max_live_latency_seconds:
            annotations = [
                {
                    **annotation,
                    "prediction": "Uncertain",
                    "confidence": None,
                    "uncertain_reason": "No reliable update",
                }
                for annotation in annotations
            ]
        height, width = image.shape[:2]
        for annotation in annotations:
            _draw_live_annotation(image, annotation, width, height)
        if self.recording is not None:
            self.recording.write(image, self.settings.live.recording_fps)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            self._worker_wakeup.set()
            worker = getattr(self, "_worker", None)
            if worker is not None and worker.is_alive() and worker is not current_thread():
                worker.join(timeout=2.0)
            if self.recording is not None:
                self.recording.stop()
            for runner in (self.landmarker, self.hand_landmarker, self.object_detector):
                if runner is not None:
                    try:
                        runner.__exit__(None, None, None)
                    except Exception:
                        pass

    def on_ended(self) -> None:
        """Release resources when streamlit-webrtc ends the input track."""

        self.close()

    def __del__(self) -> None:
        self.close()
