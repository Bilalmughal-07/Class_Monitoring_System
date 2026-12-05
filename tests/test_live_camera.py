from pathlib import Path
from threading import Event

import cv2
import numpy as np

from src.config import load_settings
from src.data.feature_contract import FEATURE_NAMES
from src.live_camera.processor import (
    LiveCameraProcessor,
    LiveRecordingState,
    LiveStats,
    _resize_for_inference,
)


def test_live_stats_reports_distribution_and_coverage():
    stats = LiveStats()
    stats.record_frame(2, ["Attentive", "Inattentive"])
    stats.record_frame(1, ["Uncertain"])

    snapshot = stats.snapshot()

    assert snapshot.frames_processed == 2
    assert snapshot.detected_faces == 3
    assert snapshot.attentive == 1
    assert snapshot.inattentive == 1
    assert snapshot.uncertain == 1
    assert snapshot.coverage == 200 / 3
    assert snapshot.attentive_percentage == 100 / 3
    assert snapshot.inattentive_percentage == 100 / 3
    assert snapshot.uncertain_percentage == 100 / 3


def test_live_stats_rejects_unknown_prediction():
    stats = LiveStats()
    try:
        stats.record_frame(1, ["Unknown"])
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("Unsupported live prediction was accepted")


def test_live_stats_reports_performance_metrics():
    stats = LiveStats()
    for _ in range(5):
        stats.record_incoming_frame()
    stats.record_skipped_frame()
    stats.record_skipped_frame()
    stats.record_inference(1, ["Attentive"], latency_ms=42.0)

    snapshot = stats.snapshot()

    assert snapshot.frames_received == 5
    assert snapshot.frames_processed == 1
    assert snapshot.skipped_frames == 2
    assert snapshot.dropped_frames == 0
    assert snapshot.incoming_fps is not None
    assert snapshot.inference_fps is not None
    assert snapshot.average_latency_ms == 42.0
    assert snapshot.error is None

    stats.record_error("test failure")
    assert stats.snapshot().error == "test failure"


def test_live_stats_reports_sharpness_diagnostics():
    stats = LiveStats()
    stats.record_inference(
        2,
        ["Uncertain", "Attentive"],
        latency_ms=20.0,
        sharpness_values=[10.0, 30.0],
        low_sharpness_faces=1,
    )

    snapshot = stats.snapshot()

    assert snapshot.mean_face_sharpness == 20.0
    assert snapshot.sharpness_samples == 2
    assert snapshot.low_sharpness_percentage == 50.0


def test_resize_for_inference_caps_width():
    image = np.zeros((480, 1280, 3), dtype=np.uint8)
    resized = _resize_for_inference(image, 640)
    assert resized.shape == (240, 640, 3)


def test_recording_state_writes_and_finalizes_video(tmp_path: Path):
    recording = LiveRecordingState()
    output = tmp_path / "live.mp4"
    recording.configure(enabled=True, output_path=output, recording_fps=5.0)
    recording.write(np.zeros((120, 160, 3), dtype=np.uint8), 5.0)
    completed = recording.stop()

    assert completed == output
    assert output.exists()
    capture = cv2.VideoCapture(str(output))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 1
    capture.release()


def test_live_processor_batches_valid_faces_and_decimates(
    monkeypatch,
):
    class FakeLandmarkerRunner:
        def __init__(self, path, num_faces):
            del path, num_faces

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

    class FakeModel:
        classes_ = np.array([0, 1])

        def __init__(self):
            self.calls = []
            self.called = Event()

        def predict_proba(self, frame):
            self.calls.append(frame)
            self.called.set()
            return np.array([[0.8, 0.2], [0.4, 0.6]])

    class FakeFrame:
        def to_ndarray(self, format):
            assert format == "bgr24"
            return np.zeros((120, 160, 3), dtype=np.uint8)

    model = FakeModel()
    features = {name: 0.1 for name in FEATURE_NAMES}

    def fake_extract(frame_bgr, timestamp_ms, landmarker, min_sharpness):
        del frame_bgr, timestamp_ms, landmarker
        assert min_sharpness == 20.0
        return [
            {
                "features": features.copy(),
                "quality_score": 0.9,
                "quality_reason": "ok",
                "bbox": (0.1, 0.1, 0.2, 0.2),
                "temporary_face_index": 0,
            },
            {
                "features": features.copy(),
                "quality_score": 0.9,
                "quality_reason": "ok",
                "bbox": (0.5, 0.1, 0.2, 0.2),
                "temporary_face_index": 1,
            },
        ]

    monkeypatch.setattr("src.live_camera.processor.FaceLandmarkerRunner", FakeLandmarkerRunner)
    monkeypatch.setattr("src.live_camera.processor.extract_frame_features", fake_extract)
    monkeypatch.setattr("src.live_camera.processor.joblib.load", lambda path: model)
    settings = load_settings()
    processor = LiveCameraProcessor(
        landmarker_path="unused.task",
        model_path="unused.joblib",
        settings=settings,
        stats=LiveStats(),
    )
    processor.inference_interval = 10.0

    processor.recv(FakeFrame())
    processor.recv(FakeFrame())

    assert model.called.wait(1.0)
    assert len(model.calls) >= 1
    assert len(model.calls[0]) == 2
    snapshot = processor.stats.snapshot()
    assert snapshot.frames_received == 2
    assert snapshot.frames_processed == 1
    processor.close()
