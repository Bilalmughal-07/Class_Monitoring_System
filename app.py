"""Streamlit entry point for the recorded-video attentiveness MVP."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from src.bootstrap import ensure_system_assets
from src.config import load_settings
from src.pipeline.video_groups import (
    VideoInterval,
    build_group_timeline,
    group_overlapping_videos,
)
from src.pipeline.video_processor import process_video, read_video_metadata
from src.vision.quality import DEFAULT_MIN_SHARPNESS, SHARPNESS_REFERENCE_SIZE

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "attentiveness_pipeline.joblib"
LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"
HAND_LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
OBJECT_DETECTOR_PATH = ROOT / "models" / "efficientdet_lite0.tflite"
METRICS_PATH = ROOT / "reports" / "metrics" / "internal_metrics.json"

st.set_page_config(page_title="Classroom Attentiveness MVP", page_icon="🎓", layout="wide")
ensure_system_assets(ROOT, status_callback=lambda msg: st.info(msg))
settings = load_settings(ROOT / "config" / "settings.yaml")


def _format_rate(value: float | None) -> str:
    return "No reliable prediction" if value is None else f"{value:.1f}%"


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    total = max(0, int(round(seconds)))
    minutes, remainder = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return (
        f"{hours:02d}:{minutes:02d}:{remainder:02d}" if hours else f"{minutes:02d}:{remainder:02d}"
    )


def _show_results(result: dict) -> None:
    required_artifacts = {"summary_json", "window_summary_csv", "face_summary_csv"}
    if not required_artifacts.issubset(result):
        st.warning(
            "This result was created by an older app version. Re-run the video "
            "to generate the full report."
        )
        return
    manifest = result["manifest"]
    aggregate = manifest["aggregate"]
    summary = json.loads(Path(result["summary_json"]).read_text(encoding="utf-8"))
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Attentive (all observations)",
        _format_rate(summary["attentive_percentage_all_observations"]),
    )
    col2.metric(
        "Inattentive (all observations)",
        _format_rate(summary["inattentive_percentage_all_observations"]),
    )
    col3.metric(
        "Uncertain (all observations)",
        _format_rate(summary["uncertain_percentage_all_observations"]),
    )
    col4.metric("Prediction coverage", _format_rate(summary["prediction_coverage"]))
    reliable_col, uncertain_col = st.columns(2)
    reliable_col.metric(
        "Attentive among reliable predictions",
        _format_rate(summary["attentive_rate_reliable_only"]),
    )
    uncertain_col.metric("Uncertain observations", summary["uncertain_predictions"])
    st.subheader("Video summary")
    summary_rows = {
        "Video duration": _format_duration(summary["video_duration_seconds"]),
        "Resolution": f"{summary['resolution']['width']} × {summary['resolution']['height']}",
        "Frame rate": f"{summary['frame_rate_fps']:.2f} FPS",
        "Frames processed": manifest["processed_frames"],
        "Average visible faces per sampled frame": summary["average_visible_faces"],
        "Maximum visible faces in one sampled frame": summary["maximum_visible_faces"],
        "Temporary face tracks observed": summary["temporary_face_tracks_observed"],
        "Total face detections": summary["total_face_detections"],
        "Average face-quality score": summary["average_face_quality_score"],
        "Frames with no usable face": _format_rate(
            summary["frames_with_no_usable_face_percentage"]
        ),
        "Frames with multiple faces": _format_rate(
            summary["frames_with_multiple_faces_percentage"]
        ),
    }
    st.dataframe(pd.DataFrame([summary_rows]), width="stretch", hide_index=True)
    for warning in summary.get("warnings", []):
        st.caption(f"Note: {warning}")
    st.caption(
        f"Processed {manifest['processed_frames']} frames, sampled {manifest['sampled_frames']}, "
        f"and detected {manifest['detected_faces']} face observations."
    )
    if aggregate["valid_predictions"] == 0:
        st.warning("No reliable attentiveness result could be generated for this video.")
    st.video(Path(result["video_path"]).read_bytes(), format="video/mp4")
    preview_value = result.get("preview_path")
    if preview_value:
        preview_path = Path(preview_value)
        if preview_path.exists():
            st.image(preview_path.read_bytes(), caption="Annotated preview frame")
    predictions = pd.read_csv(result["csv_path"])
    if predictions.empty:
        st.info("No reliable face detected during this video.")
    else:
        st.subheader("Anonymous prediction records")
        st.caption(
            "Face numbers are temporary processing labels for this uploaded video only; "
            "they do not identify students or represent unique student counts."
        )
        st.dataframe(predictions, width="stretch")
        face_summary = pd.read_csv(result["face_summary_csv"])
        st.subheader("Per-face analysis")
        st.dataframe(face_summary, width="stretch", hide_index=True)
    st.subheader("Downloadable outputs")
    st.download_button(
        "Download annotated video",
        data=Path(result["video_path"]).read_bytes(),
        file_name="annotated_lecture_video.mp4",
        mime="video/mp4",
    )
    st.download_button(
        "Download prediction CSV",
        data=Path(result["csv_path"]).read_bytes(),
        file_name="predictions.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download time-window summary CSV",
        data=Path(result["window_summary_csv"]).read_bytes(),
        file_name="window_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download per-face summary CSV",
        data=Path(result["face_summary_csv"]).read_bytes(),
        file_name="face_summary.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download overall summary JSON",
        data=Path(result["summary_json"]).read_bytes(),
        file_name="summary.json",
        mime="application/json",
    )


def _show_timeline(result: dict) -> None:
    if "window_summary_csv" not in result:
        st.warning("Re-run the video to generate the time-window summary.")
        return
    timeline = pd.read_csv(result["window_summary_csv"])
    if timeline.empty:
        st.info("No time windows were generated for this video.")
        return
    timeline["chart_time"] = timeline["start_time"]
    distribution = timeline.set_index("chart_time")[
        ["attentive_percentage", "inattentive_percentage", "uncertain_percentage"]
    ].fillna(0)
    st.subheader("Stacked attentiveness distribution")
    st.area_chart(distribution)
    st.subheader("Reliable attentive rate and coverage")
    st.line_chart(
        timeline.set_index("chart_time")[
            ["attentive_rate_reliable_only", "prediction_coverage"]
        ].fillna(0)
    )
    st.subheader("Visible-face count")
    st.line_chart(timeline.set_index("chart_time")[["average_visible_faces"]].fillna(0))
    st.dataframe(timeline, width="stretch", hide_index=True)


st.title("AI-Based Student Attentiveness Detection")
st.caption("Anonymous visual-behavior proxy analysis for online-class webcam/video-call footage")
with st.sidebar:
    st.header("MVP status")
    st.write(f"Sampling target: {settings.runtime.frame_sampling_fps:g} FPS")
    st.write(f"Window: {settings.runtime.window_seconds:g} seconds")
    st.write(f"Confidence gate: {settings.runtime.confidence_threshold:.2f}")

st.warning(
    "This system estimates observable visual cues; it does not prove internal attention. "
    "It does not perform face recognition, student naming, or persistent identity tracking."
)

analyze_tab, results_tab, timeline_tab, evaluation_tab, limitations_tab = st.tabs(
    ["Analyze Video", "Results", "Timeline", "Model Evaluation", "Limitations"]
)

with analyze_tab:
    st.subheader("Processing settings")
    sampling_fps = st.slider(
        "Frame sampling rate (FPS)",
        min_value=0.5,
        max_value=10.0,
        value=float(settings.runtime.frame_sampling_fps),
        step=0.5,
    )
    confidence_threshold = st.slider(
        "Confidence threshold",
        min_value=0.50,
        max_value=0.95,
        value=float(settings.runtime.confidence_threshold),
        step=0.05,
    )
    min_quality_score = st.slider(
        "Minimum face-quality score",
        min_value=0.0,
        max_value=1.0,
        value=float(settings.runtime.min_quality_score),
        step=0.05,
    )
    min_sharpness = st.slider(
        "Minimum normalized sharpness",
        min_value=0.0,
        max_value=100.0,
        value=DEFAULT_MIN_SHARPNESS,
        step=1.0,
        help=(
            "Experimental cutoff for Laplacian sharpness after resizing each face crop to a "
            f"{SHARPNESS_REFERENCE_SIZE}-pixel longest edge. Compare sharpness and raw_sharpness "
            "in predictions.csv. A value of 0 disables this rejection gate for experimentation."
        ),
    )
    run_settings = replace(
        settings,
        runtime=replace(
            settings.runtime,
            frame_sampling_fps=sampling_fps,
            confidence_threshold=confidence_threshold,
            min_quality_score=min_quality_score,
        ),
    )
    uploaded_files = st.file_uploader(
        "Upload recorded online-class webcam or video-call footage",
        type=["mp4", "avi", "mov", "mkv"],
        accept_multiple_files=True,
        help=(
            "Use consented online-class footage. Embedded creation timestamps are treated as "
            "estimated start times; missing or inaccurate times can be overridden."
        ),
    )
    if uploaded_files:
        entries = []
        metadata_errors = []
        with tempfile.TemporaryDirectory(prefix="attentiveness_metadata_") as metadata_dir:
            for index, uploaded_file in enumerate(uploaded_files):
                metadata_path = Path(metadata_dir) / f"{index}_{Path(uploaded_file.name).name}"
                metadata_path.write_bytes(uploaded_file.getbuffer())
                try:
                    metadata = read_video_metadata(metadata_path)
                except ValueError as exc:
                    metadata = None
                    metadata_errors.append(f"{uploaded_file.name}: {exc}")
                entries.append(
                    {
                        "name": uploaded_file.name,
                        "upload": uploaded_file,
                        "metadata": metadata,
                    }
                )

        for index, entry in enumerate(entries):
            metadata = entry["metadata"]
            if metadata is None:
                continue
            embedded_start = metadata.creation_time
            with st.expander(
                f"{entry['name']} — recording time",
                expanded=embedded_start is None,
            ):
                if embedded_start is None:
                    st.warning(
                        "No embedded creation timestamp was found. This clip will remain a "
                        "separate item unless you provide its recording start time."
                    )
                else:
                    embedded_utc = embedded_start.astimezone(timezone.utc)
                    st.write(
                        "Embedded creation timestamp: "
                        f"{embedded_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}"
                    )
                override = st.checkbox(
                    "Set or override start time used for grouping",
                    key=f"recording_time_override_{index}_{entry['name']}",
                )
                if override:
                    default_time = (
                        embedded_start.astimezone(timezone.utc).replace(tzinfo=None)
                        if embedded_start is not None
                        else datetime.now(timezone.utc).replace(
                            tzinfo=None, second=0, microsecond=0
                        )
                    )
                    selected_time = st.datetime_input(
                        "Video start time used for grouping (UTC)",
                        value=default_time,
                        key=f"recording_time_{index}_{entry['name']}",
                    )
                    entry["start_time"] = selected_time.replace(tzinfo=timezone.utc)
                    entry["time_source"] = "Manual override"
                else:
                    entry["start_time"] = embedded_start
                    entry["time_source"] = (
                        "Embedded metadata" if embedded_start is not None else "Unavailable"
                    )
                entry["duration_seconds"] = metadata.duration_seconds
                entry["metadata"] = metadata

        for error in metadata_errors:
            st.error(f"Could not read video metadata: {error}")
        if not metadata_errors:
            intervals = [
                VideoInterval(index, entry["start_time"], entry["duration_seconds"])
                for index, entry in enumerate(entries)
            ]
            groups = group_overlapping_videos(intervals)
            group_number_by_index = {
                index: group_number
                for group_number, group in enumerate(groups, start=1)
                for index in group
            }
            group_size_by_number = {
                group_number: len(group)
                for group_number, group in enumerate(groups, start=1)
            }
            st.subheader("Uploaded footage")
            metadata_rows = []
            for index, entry in enumerate(entries):
                metadata = entry["metadata"]
                start = entry["start_time"]
                group_number = group_number_by_index[index]
                if start is None:
                    time_group = "Not grouped — timestamp unavailable"
                elif group_size_by_number[group_number] > 1:
                    time_group = f"Group {group_number}"
                else:
                    time_group = f"Group {group_number} (single footage)"
                metadata_rows.append(
                    {
                        "Footage": entry["name"],
                        "Start time used (UTC)": (
                            start.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                            if start is not None
                            else "Unavailable"
                        ),
                        "Timestamp source": entry["time_source"],
                        "Duration": _format_duration(metadata.duration_seconds),
                        "Resolution": f"{metadata.width} × {metadata.height}",
                        "Frame rate": f"{metadata.fps:.2f} FPS",
                        "Time group": time_group,
                    }
                )
            st.dataframe(pd.DataFrame(metadata_rows), width="stretch", hide_index=True)
            if any(len(group) > 1 for group in groups):
                st.caption(
                    "A group is a connected set of clips whose time intervals overlap. "
                    "Not every clip in a group must overlap every other clip."
                )
            st.caption(
                "Container creation timestamps may be changed by editing or file transfer. "
                "Timezone-naive embedded timestamps are treated as UTC; verify or override "
                "timestamps before relying on group alignment."
            )
        if not MODEL_PATH.exists() or not LANDMARKER_PATH.exists():
            st.error(
                "Required artifacts are missing. Train the model and download "
                "models/face_landmarker.task before running inference."
            )
        elif not metadata_errors and st.button("Run analysis", type="primary"):
            run_dir = Path(tempfile.mkdtemp(prefix="attentiveness_run_"))
            try:
                progress = st.progress(0.0, text="Processing uploaded footage…")
                video_results = []
                for index, entry in enumerate(entries):
                    input_path = run_dir / f"source_{index + 1}_{Path(entry['name']).name}"
                    input_path.write_bytes(entry["upload"].getbuffer())

                    def update_progress(value: float, item_index: int = index) -> None:
                        progress.progress(
                            (item_index + value) / len(entries),
                            text=f"Processing footage {item_index + 1} of {len(entries)}…",
                        )

                    result = process_video(
                        input_path,
                        landmarker_path=LANDMARKER_PATH,
                        model_path=MODEL_PATH,
                        settings=run_settings,
                        min_sharpness=min_sharpness,
                        output_video=run_dir / f"annotated_{index + 1}.mp4",
                        output_csv=run_dir / f"predictions_{index + 1}.csv",
                        output_manifest=run_dir / f"manifest_{index + 1}.json",
                        hand_landmarker_path=HAND_LANDMARKER_PATH,
                        object_detector_path=OBJECT_DETECTOR_PATH,
                        progress_callback=update_progress,
                    )
                    video_results.append(
                        {
                            "name": entry["name"],
                            "start_time": entry["start_time"],
                            "duration_seconds": entry["duration_seconds"],
                            "result": {
                                "manifest": result.manifest,
                                "video_path": str(result.output_video),
                                "preview_path": str(result.preview_image),
                                "csv_path": str(result.output_csv),
                                "window_summary_csv": str(result.window_summary_csv),
                                "face_summary_csv": str(result.face_summary_csv),
                                "summary_json": str(result.summary_json),
                            },
                            "observations": [
                                {
                                    "timestamp_ms": record["timestamp_ms"],
                                    "prediction": record["prediction"],
                                }
                                for record in result.records
                            ],
                        }
                    )
                st.session_state["analysis_batch_result"] = {
                    "videos": video_results,
                    "groups": groups,
                }
                progress.progress(1.0, text="Analysis complete")
                st.success(
                    f"Analysis completed for {len(video_results)} footage item(s). "
                    "Open Results or Timeline to review individual and overlapping-group results."
                )
            except Exception as exc:
                st.error(f"Video batch analysis failed: {exc}")

with results_tab:
    batch_result = st.session_state.get("analysis_batch_result")
    if batch_result:
        video_results = batch_result["videos"]
        selected_video = st.selectbox(
            "Individual footage",
            range(len(video_results)),
            format_func=lambda index: video_results[index]["name"],
            key="individual_results_video",
        )
        _show_results(video_results[selected_video]["result"])
    else:
        st.info("Upload and analyze footage from the Analyze Video tab first.")

with timeline_tab:
    batch_result = st.session_state.get("analysis_batch_result")
    if batch_result:
        video_results = batch_result["videos"]
        time_groups = [
            (group_number, group)
            for group_number, group in enumerate(batch_result["groups"], start=1)
            if all(video_results[index]["start_time"] is not None for index in group)
        ]
        if time_groups and len(video_results) > 1:
            view = st.radio(
                "Timeline view",
                ["Individual footage", "Time group"],
                horizontal=True,
                key="timeline_view",
            )
        else:
            view = "Individual footage"
            if len(video_results) > 1:
                st.info(
                    "No usable recording timestamps were available for group timelines. "
                    "Each analyzed video is available individually."
                )
        if view == "Individual footage" and len(video_results) > 1 and time_groups:
            if not any(len(group) > 1 for _, group in time_groups):
                st.info(
                    "The timestamped clips form separate time groups; each group contains "
                    "one footage item."
                )
        if view == "Individual footage":
            selected_video = st.selectbox(
                "Footage timeline",
                range(len(video_results)),
                format_func=lambda index: video_results[index]["name"],
                key="individual_timeline_video",
            )
            _show_timeline(video_results[selected_video]["result"])
        else:
            selected_group_position = st.selectbox(
                "Time group",
                range(len(time_groups)),
                format_func=lambda position: (
                    f"Group {time_groups[position][0]} — "
                    + ", ".join(
                        video_results[index]["name"]
                        for index in time_groups[position][1]
                    )
                ),
                key="timeline_group",
            )
            group_number, group_indices = time_groups[selected_group_position]
            group_timeline = pd.DataFrame(
                build_group_timeline(
                    video_results,
                    group_indices,
                    window_seconds=settings.runtime.window_seconds,
                )
            )
            if group_timeline.empty:
                st.info("No timeline windows were generated for this group.")
            else:
                total_observations = int(group_timeline["face_observations"].sum())
                attentive = int(group_timeline["attentive_observations"].sum())
                inattentive = int(group_timeline["inattentive_observations"].sum())
                reliable = attentive + inattentive
                st.subheader(f"Cumulative analysis — Group {group_number}")
                st.caption(
                    "Pooled camera-level face observations, not a count of unique people. A person "
                    "visible in multiple views may contribute more than once. Estimates are visual "
                    "behavior proxies, not proof of internal attention."
                )
                summary_cols = st.columns(3)
                summary_cols[0].metric(
                    "Attentive-looking among reliable observations",
                    _format_rate(100 * attentive / reliable if reliable else None),
                )
                summary_cols[1].metric(
                    "Prediction coverage",
                    _format_rate(
                        100 * reliable / total_observations if total_observations else None
                    ),
                )
                summary_cols[2].metric("Face observations", total_observations)
                group_timeline["chart_time"] = group_timeline["start_time"]
                st.subheader("Observation distribution by elapsed time")
                st.area_chart(
                    group_timeline.set_index("chart_time")[
                        [
                            "attentive_percentage",
                            "inattentive_percentage",
                            "uncertain_percentage",
                        ]
                    ].fillna(0)
                )
                st.subheader("Reliable estimate and coverage")
                st.line_chart(
                    group_timeline.set_index("chart_time")[
                        ["attentive_rate_reliable_only", "prediction_coverage"]
                    ].fillna(0)
                )
                st.dataframe(
                    group_timeline.drop(columns="chart_time"),
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.info("Upload and analyze footage from the Analyze Video tab first.")

with evaluation_tab:
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.write(f"Selected model: `{metrics['selected_model']}`")
        st.subheader("Validation-set candidate comparison")
        rows = []
        for name, values in metrics["candidates"].items():
            rows.append(
                {
                    "model": name,
                    "accuracy": values["accuracy"],
                    "balanced_accuracy": values["balanced_accuracy"],
                    "macro_f1": values["macro_f1"],
                    "log_loss": values["log_loss"],
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")
        test_metrics = metrics["test"]
        accepted_metrics = test_metrics["accepted_metrics"]
        all_rows_metrics = test_metrics["all_rows"]
        st.subheader("Untouched test-set results")
        st.write(
            f"Confidence threshold: {test_metrics['confidence_threshold']:.2f} · "
            f"coverage: {test_metrics['coverage']:.1%} · "
            f"accepted rows: {test_metrics['accepted_rows']} / {test_metrics['total_rows']}"
        )
        st.write(
            f"Accepted-row macro-F1: {accepted_metrics['macro_f1']:.3f} · "
            f"accepted-row balanced accuracy: {accepted_metrics['balanced_accuracy']:.3f} · "
            f"all-row ROC-AUC: {all_rows_metrics['roc_auc']:.3f}"
        )
        st.subheader("Selected-model test confusion matrix (accepted rows)")
        selected_matrix = accepted_metrics["confusion_matrix"]
        st.dataframe(
            pd.DataFrame(
                selected_matrix,
                index=["Actual Attentive", "Actual Inattentive"],
                columns=["Predicted Attentive", "Predicted Inattentive"],
            ),
            width="stretch",
        )
        st.caption(
            "The public CSV has no participant/session IDs, so this row-wise processed-feature "
            "test does not measure generalization to unseen people or online-class video."
        )
    else:
        st.info("No saved evaluation metrics are available yet.")

with limitations_tab:
    st.markdown(
        """
        - The output is a proxy for observable behavior, not a measurement of internal mental state.
        - The training CSV is processed feature data from an online-learning context;
          transfer to online-class webcam/video-call footage is a domain-shift risk.
        - `Uncertain` means the observation failed a quality/confidence gate and is not
          counted as `Inattentive`.
        - The public dataset has no participant/session identifiers, so grouped evaluation
          is unavailable.
        - No names, face templates, recognition, or persistent cross-frame identities are stored.
        """
    )
