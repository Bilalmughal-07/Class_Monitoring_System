"""Streamlit live webcam analyzer with bounded inference and recording."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
except ModuleNotFoundError:
    WebRtcMode = None
    webrtc_streamer = None

from src.bootstrap import ensure_system_assets
from src.config import load_settings
from src.live_camera.processor import LiveCameraProcessor, LiveRecordingState, LiveStats
from src.vision.quality import DEFAULT_MIN_SHARPNESS, SHARPNESS_REFERENCE_SIZE
from theme import apply_visuvate_theme
from workspace_navigation import render_workspace_sidebar

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "attentiveness_pipeline.joblib"
LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"
HAND_LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
OBJECT_DETECTOR_PATH = ROOT / "models" / "efficientdet_lite0.tflite"
settings = load_settings(ROOT / "config" / "settings.yaml")

# Public STUN servers for robust cloud and cross-network WebRTC streaming
RTC_CONFIGURATION = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302", "stun:stun3.l.google.com:19302"]},
    ]
}

st.set_page_config(page_title="Live Attentiveness Analyzer", page_icon="🎥", layout="wide")
apply_visuvate_theme()
ensure_system_assets(ROOT, status_callback=lambda msg: st.info(msg))
render_workspace_sidebar(
    current_page="Live Camera",
    asset_status={
        "Classifier model": MODEL_PATH.is_file(),
        "Face landmarker": LANDMARKER_PATH.is_file(),
        "Hand landmarker": HAND_LANDMARKER_PATH.is_file(),
        "Object detector": OBJECT_DETECTOR_PATH.is_file(),
    },
)
st.title("Live Classroom Attentiveness Analyzer")
st.caption("Anonymous real-time visual-behavior analysis")
st.warning(
    "This system estimates observable visual cues. It does not perform face recognition, "
    "identify students, or prove internal cognitive attention."
)

if not MODEL_PATH.exists() or not LANDMARKER_PATH.exists():
    st.error(
        "Live analysis is unavailable because the saved classifier or MediaPipe model is missing. "
        "Train the classifier and place face_landmarker.task in models/ first."
    )
    st.stop()

if webrtc_streamer is None or WebRtcMode is None:
    st.error(
        "Live webcam support is not installed. Run `pip install -r requirements.txt` "
        "and restart Streamlit."
    )
    st.stop()

if "live_stats" not in st.session_state:
    st.session_state.live_stats = LiveStats()
if "live_recording" not in st.session_state:
    st.session_state.live_recording = LiveRecordingState()
if "live_processor_registry" not in st.session_state:
    st.session_state.live_processor_registry = {}

stats: LiveStats = st.session_state.live_stats
recording: LiveRecordingState = st.session_state.live_recording
processor_registry: dict[str, LiveCameraProcessor] = st.session_state.live_processor_registry

st.subheader("Live performance settings")
settings_columns = st.columns(5)
settings_columns[0].metric("Inference rate", f"{settings.live.inference_fps:.1f} FPS")
settings_columns[1].metric("Inference width", f"{settings.live.display_width}px")
settings_columns[2].metric("Max faces", settings.live.max_faces)
settings_columns[3].metric("Queue limit", settings.live.max_pending_frames)
settings_columns[4].metric("Latency target", f"{settings.live.max_live_latency_seconds:.1f}s")

recording_enabled = st.checkbox(
    "Record annotated video (enable before starting the camera)",
    value=False,
    key="live_recording_enabled",
)
if "live_recording_path" not in st.session_state:
    recording_directory = Path(tempfile.gettempdir()) / "classroom_attentiveness_live"
    st.session_state.live_recording_path = (
        recording_directory / f"annotated_live_{time.time_ns()}.mp4"
    )
recording.configure(
    enabled=recording_enabled,
    output_path=st.session_state.live_recording_path,
    recording_fps=settings.live.recording_fps,
)

controls = st.columns(4)
controls[0].write(f"Confidence threshold: {settings.runtime.confidence_threshold:.2f}")
controls[1].write(f"Minimum quality: {settings.runtime.min_quality_score:.2f}")
controls[2].write(f"Recording rate: {settings.live.recording_fps:.1f} FPS")
min_sharpness = st.slider(
    "Minimum normalized sharpness",
    min_value=0.0,
    max_value=100.0,
    value=DEFAULT_MIN_SHARPNESS,
    step=1.0,
    help=(
        f"Experimental cutoff after resizing each face crop to a "
        f"{SHARPNESS_REFERENCE_SIZE}-pixel longest edge. Set to 0 to disable this gate for "
        "testing."
    ),
)
if controls[3].button("Reset live summary"):
    stats.reset()
    st.rerun()


def create_processor() -> LiveCameraProcessor:
    try:
        processor = LiveCameraProcessor(
            landmarker_path=LANDMARKER_PATH,
            model_path=MODEL_PATH,
            settings=settings,
            stats=stats,
            recording=recording,
            hand_landmarker_path=HAND_LANDMARKER_PATH,
            object_detector_path=OBJECT_DETECTOR_PATH,
            min_sharpness=min_sharpness,
        )
    except Exception as exc:
        stats.record_error(f"Processor initialization failed: {type(exc).__name__}: {exc}")
        raise
    processor_registry["processor"] = processor
    return processor


webrtc_streamer(
    key="live-attentiveness-camera",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
    video_processor_factory=create_processor,
    async_processing=False,
    video_receiver_size=settings.live.max_pending_frames,
)


def render_live_summary() -> None:
    snapshot = stats.snapshot()
    if snapshot.error:
        st.error(f"Live processor error: {snapshot.error}")
    st.subheader("Live performance")
    performance_columns = st.columns(5)
    performance_columns[0].metric(
        "Incoming FPS",
        f"{snapshot.incoming_fps:.1f}" if snapshot.incoming_fps is not None else "N/A",
    )
    performance_columns[1].metric(
        "Inference FPS",
        f"{snapshot.inference_fps:.1f}" if snapshot.inference_fps is not None else "N/A",
    )
    performance_columns[2].metric(
        "Latency",
        f"{snapshot.average_latency_ms:.0f} ms"
        if snapshot.average_latency_ms is not None
        else "N/A",
    )
    performance_columns[3].metric("Skipped frames", snapshot.skipped_frames)
    performance_columns[4].metric("Dropped frames", snapshot.dropped_frames)
    if snapshot.result_age_ms is not None:
        st.caption(f"Latest result age: {snapshot.result_age_ms:.0f} ms")

    st.subheader("Live summary")
    columns = st.columns(5)
    columns[0].metric("Inference frames", snapshot.frames_processed)
    average_faces = (
        round(snapshot.detected_faces / snapshot.frames_processed, 2)
        if snapshot.frames_processed
        else 0
    )
    columns[1].metric("Average visible faces", average_faces)
    attentive = (
        f"{snapshot.attentive_percentage:.1f}%"
        if snapshot.attentive_percentage is not None
        else "N/A"
    )
    inattentive = (
        f"{snapshot.inattentive_percentage:.1f}%"
        if snapshot.inattentive_percentage is not None
        else "N/A"
    )
    uncertain = (
        f"{snapshot.uncertain_percentage:.1f}%"
        if snapshot.uncertain_percentage is not None
        else "N/A"
    )
    columns[2].metric("Attentive", attentive)
    columns[3].metric("Inattentive", inattentive)
    columns[4].metric("Uncertain", uncertain)
    coverage = f"{snapshot.coverage:.1f}%" if snapshot.coverage is not None else "N/A"
    st.metric("Prediction coverage", coverage)
    diagnostic_columns = st.columns(2)
    mean_sharpness = (
        f"{snapshot.mean_face_sharpness:.1f}"
        if snapshot.mean_face_sharpness is not None
        else "N/A"
    )
    low_sharpness = (
        f"{snapshot.low_sharpness_percentage:.1f}%"
        if snapshot.low_sharpness_percentage is not None
        else "N/A"
    )
    diagnostic_columns[0].metric(
        "Mean face sharpness (raw)",
        mean_sharpness,
        help=f"{snapshot.sharpness_samples} samples",
    )
    diagnostic_columns[1].metric("Low-sharpness rejections", low_sharpness)
    st.caption(
        "Raw sharpness depends on face crop scale and video encoding; compare results at similar "
        "face sizes and resolutions."
    )

    if recording.error:
        st.error(recording.error)
    elif recording.completed_path is not None:
        st.success(f"Annotated recording ready ({recording.frames_written} frames).")
        st.download_button(
            "Download annotated live video",
            data=recording.completed_path.read_bytes(),
            file_name="annotated_live_video.mp4",
            mime="video/mp4",
            key="download_annotated_live_video",
        )
    elif recording_enabled:
        st.info("Recording is armed. Stop the webcam to finalize the downloadable video.")


if hasattr(st, "fragment"):

    @st.fragment(run_every="1s")
    def _auto_refresh_summary() -> None:
        render_live_summary()

    _auto_refresh_summary()
else:
    render_live_summary()

st.info(
    "Face numbers are temporary labels for this live session only. They do not represent "
    "student identities or persistent tracking across sessions."
)
