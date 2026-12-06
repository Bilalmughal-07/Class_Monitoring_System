"""Streamlit entry point for the recorded-video attentiveness MVP."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics.lesson_reports import (
    create_aggregate_report,
    load_aggregate_report,
    render_aggregate_html,
)
from src.bootstrap import ensure_system_assets
from src.config import load_settings
from src.pipeline.video_groups import (
    VideoInterval,
    build_group_timeline,
    group_overlapping_videos,
)
from src.pipeline.video_processor import process_video, read_video_metadata
from src.vision.quality import DEFAULT_MIN_SHARPNESS, SHARPNESS_REFERENCE_SIZE
from theme import apply_visuvate_theme
from workspace_navigation import WORKFLOWS, render_workspace_sidebar

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "attentiveness_pipeline.joblib"
LANDMARKER_PATH = ROOT / "models" / "face_landmarker.task"
HAND_LANDMARKER_PATH = ROOT / "models" / "hand_landmarker.task"
OBJECT_DETECTOR_PATH = ROOT / "models" / "efficientdet_lite0.tflite"
METRICS_PATH = ROOT / "reports" / "metrics" / "internal_metrics.json"

st.set_page_config(page_title="Classroom Attentiveness | Workspace", page_icon="🎓", layout="wide")
apply_visuvate_theme()
assets_ready = ensure_system_assets(ROOT, status_callback=lambda msg: st.info(msg))
settings = load_settings(ROOT / "config" / "settings.yaml")
selected_workflow = render_workspace_sidebar(
    current_page="Home",
    asset_status={
        "Classifier model": MODEL_PATH.is_file(),
        "Face landmarker": LANDMARKER_PATH.is_file(),
        "Hand landmarker": HAND_LANDMARKER_PATH.is_file(),
        "Object detector": OBJECT_DETECTOR_PATH.is_file(),
    },
)
if "comparison_reports" not in st.session_state:
    st.session_state["comparison_reports"] = []
if "comparison_upload_epoch" not in st.session_state:
    st.session_state["comparison_upload_epoch"] = 0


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


def _format_elapsed(seconds: float) -> str:
    return _format_duration(seconds) or "00:00"


def _comparison_report_label(index: int, reports: list[dict]) -> str:
    report = reports[index]
    created_at = datetime.fromisoformat(report["created_at_utc"])
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    timestamp = created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    group_count = len(report["groups"])
    group_label = "time group" if group_count == 1 else "time groups"
    title = report["lesson_title"]
    if timestamp not in title:
        title = f"{title} — {timestamp}"
    label = f"{title} · {group_count} {group_label}"
    if sum(
        other["lesson_title"] == report["lesson_title"]
        and other["created_at_utc"] == report["created_at_utc"]
        and len(other["groups"]) == group_count
        for other in reports
    ) > 1:
        label = f"{label} · {report['report_id'][:8]}"
    return label


def _build_aggregate_export(batch: dict, lesson_title: str) -> dict:
    return create_aggregate_report(
        lesson_title=lesson_title,
        report_id=batch["report_id"],
        created_at_utc=batch["created_at_utc"],
        settings=batch["settings"],
        groups=[
            {**group, "lesson_title": lesson_title}
            for group in batch["group_summaries"]
        ],
        events=batch["events"],
    )


def _remove_batch_temp_files(batch: dict) -> None:
    temp_directory = batch.get("temp_directory")
    if temp_directory is not None:
        temp_directory.cleanup()
        return
    run_path_value = batch.get("temp_dir")
    if not run_path_value:
        return
    run_path = Path(run_path_value).resolve()
    temp_root = Path(tempfile.gettempdir()).resolve()
    if run_path.parent != temp_root or not run_path.name.startswith("attentiveness_run_"):
        raise ValueError("Refusing to remove an unexpected analysis directory.")
    if run_path.exists():
        shutil.rmtree(run_path)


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
    st.caption(
        "Coverage is the share of detected face observations with a reliable prediction. "
        "Uncertain observations are not counted as attentive or inattentive; these are not "
        "unique-student estimates."
    )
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


def _render_timeline(
    timeline: pd.DataFrame,
    *,
    batch: dict,
    group_number: int,
    offset_seconds: float,
    duration_seconds: float,
    form_key: str,
) -> None:
    if timeline.empty:
        st.info("No time windows were generated for this video.")
        return
    observations = int(timeline["face_observations"].fillna(0).sum())
    attentive = int(timeline["attentive_observations"].fillna(0).sum())
    inattentive = int(timeline["inattentive_observations"].fillna(0).sum())
    uncertain = int(timeline["uncertain_observations"].fillna(0).sum())
    reliable = attentive + inattentive
    sampled_frames = (
        int(timeline["frames_sampled"].fillna(0).sum())
        if "frames_sampled" in timeline
        else None
    )
    cols = st.columns(4)
    cols[0].metric("Face observations", observations)
    cols[1].metric(
        "Attentive-looking among reliable",
        _format_rate(100 * attentive / reliable if reliable else None),
    )
    cols[2].metric(
        "Prediction coverage",
        _format_rate(100 * reliable / observations if observations else None),
    )
    cols[3].metric("Uncertain observations", uncertain)
    if sampled_frames is not None:
        no_face_frames = (
            int(timeline["frames_without_usable_faces"].fillna(0).sum())
            if "frames_without_usable_faces" in timeline
            else None
        )
        frame_label = "camera frames" if "video_sources" in timeline else "frames"
        st.caption(
            f"{sampled_frames} {frame_label} sampled; "
            f"{no_face_frames if no_face_frames is not None else 'N/A'} had no usable face. "
            "Coverage is reliable observations divided by all face observations; "
            "uncertain observations are excluded from the reliable-only rate. "
            "Rates are observation-weighted, not estimates of unique students."
        )
    else:
        st.caption(
            "Combined camera-face observations are pooled without cross-camera identity matching; "
            "the same person may contribute more than once."
        )

    distribution_figure = go.Figure()
    for column, label, color in (
        ("attentive_percentage", "Attentive-looking", "#2878d0"),
        ("inattentive_percentage", "Inattentive-looking", "#d05b4e"),
        ("uncertain_percentage", "Uncertain", "#8893a3"),
    ):
        distribution_figure.add_trace(
            go.Scatter(
                x=timeline["start_time_seconds"],
                y=timeline[column],
                mode="lines+markers",
                name=label,
                line={"color": color},
                connectgaps=False,
            )
        )
    _add_event_lines(
        distribution_figure,
        batch["events"],
        group_number=group_number,
        offset_seconds=offset_seconds,
        duration_seconds=duration_seconds,
    )
    distribution_figure.update_layout(
        title="Observation distribution by elapsed time",
        xaxis_title="Elapsed time (seconds)",
        yaxis_title="Share of face observations (%)",
        yaxis={"range": [0, 100]},
        legend={"orientation": "h"},
    )
    st.plotly_chart(distribution_figure, width="stretch")

    reliable_figure = go.Figure()
    for column, label, color in (
        ("attentive_rate_reliable_only", "Attentive-looking among reliable", "#2878d0"),
        ("prediction_coverage", "Prediction coverage", "#1a9b79"),
    ):
        reliable_figure.add_trace(
            go.Scatter(
                x=timeline["start_time_seconds"],
                y=timeline[column],
                mode="lines+markers",
                name=label,
                line={"color": color},
                connectgaps=False,
            )
        )
    _add_event_lines(
        reliable_figure,
        batch["events"],
        group_number=group_number,
        offset_seconds=offset_seconds,
        duration_seconds=duration_seconds,
    )
    reliable_figure.update_layout(
        title="Reliable estimate and coverage",
        xaxis_title="Elapsed time (seconds)",
        yaxis_title="Percentage",
        yaxis={"range": [0, 100]},
        legend={"orientation": "h"},
    )
    st.plotly_chart(reliable_figure, width="stretch")
    st.dataframe(timeline, width="stretch", hide_index=True)
    _render_event_editor(
        batch,
        group_number=group_number,
        offset_seconds=offset_seconds,
        duration_seconds=duration_seconds,
        form_key=form_key,
    )


def _add_event_lines(
    figure: go.Figure,
    events: list[dict],
    *,
    group_number: int,
    offset_seconds: float,
    duration_seconds: float,
) -> None:
    for event in events:
        if event["group_number"] != group_number:
            continue
        elapsed = float(event["elapsed_seconds"]) - offset_seconds
        if 0 <= elapsed <= duration_seconds:
            figure.add_vline(
                x=elapsed,
                line_dash="dash",
                line_color="#e89034",
                annotation_text=event["label"],
                annotation_position="top",
            )


def _render_event_editor(
    batch: dict,
    *,
    group_number: int,
    offset_seconds: float,
    duration_seconds: float,
    form_key: str,
) -> None:
    st.subheader("Lesson reflection events")
    st.caption(
        "Markers add teacher-provided context only; they do not change predictions or show that "
        "an activity caused a trend."
    )
    with st.form(f"event_form_{form_key}"):
        elapsed = st.number_input(
            "Event time in this timeline (seconds)",
            min_value=0.0,
            max_value=max(0.0, duration_seconds),
            value=0.0,
            step=10.0,
            key=f"event_seconds_{form_key}",
        )
        category = st.selectbox(
            "Activity",
            [
                "Question/response",
                "Explanation",
                "Discussion",
                "Activity",
                "Break",
                "Transition",
                "Other",
            ],
            key=f"event_category_{form_key}",
        )
        custom_label = st.text_input(
            "Custom activity label (optional)",
            key=f"event_label_{form_key}",
        )
        note = st.text_area("Teacher note (optional)", key=f"event_note_{form_key}")
        submitted = st.form_submit_button("Add event")
    if submitted:
        label = custom_label.strip() if category == "Other" and custom_label.strip() else category
        batch["events"].append(
            {
                "event_id": uuid4().hex,
                "group_number": group_number,
                "elapsed_seconds": offset_seconds + elapsed,
                "label": label,
                "note": note.strip(),
            }
        )
        st.rerun()

    visible_events = []
    for event in batch["events"]:
        if event["group_number"] != group_number:
            continue
        local_time = float(event["elapsed_seconds"]) - offset_seconds
        if 0 <= local_time <= duration_seconds:
            visible_events.append(
                {
                    "Time": _format_elapsed(local_time),
                    "Activity": event["label"],
                    "Note": event["note"],
                }
            )
    if visible_events:
        st.dataframe(pd.DataFrame(visible_events), width="stretch", hide_index=True)


def _studio_kpis(batch: dict | None) -> tuple[str, str, str]:
    if not batch:
        return "—", "—", "—"

    observations = 0
    reliable_predictions = 0
    attentive_predictions = 0
    for video in batch.get("videos", []):
        manifest = video["result"]["manifest"]
        aggregate = manifest["aggregate"]
        observations += int(manifest.get("detected_faces", 0))
        reliable_predictions += int(aggregate.get("valid_predictions", 0))
        attentive_predictions += int(aggregate.get("attentive", 0))

    attentive_rate = (
        f"{100 * attentive_predictions / reliable_predictions:.1f}%"
        if reliable_predictions
        else "—"
    )
    coverage = (
        f"{100 * reliable_predictions / observations:.1f}%"
        if observations
        else "—"
    )
    return attentive_rate, f"{observations:,}", coverage


def _render_studio_timeline(timeline: pd.DataFrame, title: str) -> None:
    if timeline.empty:
        st.info("No timeline windows are available for this group.")
        return

    figure = go.Figure()
    for column, label, color in (
        ("attentive_rate_reliable_only", "Attentive-looking / reliable", "#0099FF"),
        ("prediction_coverage", "Prediction coverage", "#9A9A9A"),
    ):
        if column in timeline:
            figure.add_trace(
                go.Scatter(
                    x=timeline["start_time_seconds"],
                    y=timeline[column],
                    mode="lines+markers",
                    name=label,
                    line={"color": color},
                    connectgaps=False,
                )
            )
    figure.update_layout(
        title=title,
        paper_bgcolor="#000000",
        plot_bgcolor="#0A0A0A",
        font={"color": "#9A9A9A", "family": "Geist"},
        margin={"l": 16, "r": 16, "t": 48, "b": 16},
        xaxis={
            "title": "Elapsed time (seconds)",
            "gridcolor": "#292929",
            "zerolinecolor": "#292929",
        },
        yaxis={
            "title": "Percentage",
            "range": [0, 100],
            "gridcolor": "#292929",
            "zerolinecolor": "#292929",
        },
        legend={"orientation": "h", "y": -0.25},
    )
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})


def _render_studio_workspace(
    batch: dict | None,
    *,
    assets_ready: bool,
    settings,
) -> tuple[float, float, float, float]:
    status_text = "ASSETS READY" if assets_ready else "SETUP REQUIRED"
    st.html(
        f"""
        <header class="studio-header">
            <div>
                <div class="studio-eyebrow">01 / WORKSPACE</div>
                <h1 class="studio-title">Classroom Attentiveness</h1>
                <p class="studio-description">
                    A measured view of visible classroom behaviors, not a measure of internal
                    attention.
                </p>
            </div>
            <div class="studio-status">
                <span class="studio-status-dot"></span>
                <span>{status_text}</span>
            </div>
        </header>
        """
    )

    kpi_values = _studio_kpis(batch)
    with st.container(key="kpi_card"):
        kpi_columns = st.columns(3, gap="medium")
        for column, label, value, help_text in zip(
            kpi_columns,
            (
                "Attentive-looking / reliable",
                "Face observations",
                "Prediction coverage",
            ),
            kpi_values,
            (
                "Share of reliable predictions labeled attentive-looking; not a student-level "
                "measure.",
                "Total face observations in the active analysis batch; not unique people.",
                "Share of detected face observations with a reliable prediction.",
            ),
            strict=True,
        ):
            with column:
                with st.container(border=True):
                    st.metric(label, value, help=help_text)

    canvas_column, inspector_column = st.columns(
        [3, 1],
        gap="large",
        vertical_alignment="top",
    )
    with inspector_column:
        with st.container(border=True, key="inspector_panel"):
            st.html('<div class="studio-inspector-heading">PARAMETERS</div>')
            sampling_fps = st.slider(
                "Frame sampling rate (FPS)",
                min_value=0.5,
                max_value=10.0,
                value=float(settings.runtime.frame_sampling_fps),
                step=0.5,
                key="studio_sampling_fps",
            )
            confidence_threshold = st.slider(
                "Next-run confidence threshold",
                min_value=0.50,
                max_value=0.95,
                value=float(settings.runtime.confidence_threshold),
                step=0.05,
                key="studio_confidence_threshold",
            )
            min_quality_score = st.slider(
                "Minimum face-quality score",
                min_value=0.0,
                max_value=1.0,
                value=float(settings.runtime.min_quality_score),
                step=0.05,
                key="studio_min_quality_score",
            )
            min_sharpness = st.slider(
                "Minimum normalized sharpness",
                min_value=0.0,
                max_value=100.0,
                value=DEFAULT_MIN_SHARPNESS,
                step=1.0,
                help=(
                    "Experimental cutoff for Laplacian sharpness after resizing each face crop "
                    f"to a {SHARPNESS_REFERENCE_SIZE}-pixel longest edge. A value of 0 disables "
                    "this rejection gate."
                ),
                key="studio_min_sharpness",
            )

            st.html('<div class="studio-inspector-heading">FILTERS</div>')
            prediction_filter = st.pills(
                "Prediction state",
                ["All", "Attentive", "Inattentive", "Uncertain"],
                default="All",
                key="studio_prediction_filter",
                width="stretch",
            )
            include_uncertain = st.toggle(
                "Include uncertain observations",
                value=True,
                key="studio_include_uncertain",
            )
            confidence_floor = st.slider(
                "Observation confidence floor",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                key="studio_observation_confidence_floor",
            )

            st.html('<div class="studio-inspector-heading">EXPORT</div>')
            selected_video = None
            if batch and batch.get("videos"):
                videos = batch["videos"]
                selected_video_index = st.selectbox(
                    "Source footage",
                    range(len(videos)),
                    format_func=lambda index: videos[index]["name"],
                    key=f"studio_source_{batch['report_id']}",
                )
                selected_video = videos[selected_video_index]
                export_kind = st.selectbox(
                    "Artifact",
                    ["Prediction records (CSV)", "Summary (JSON)"],
                    key=f"studio_export_kind_{batch['report_id']}",
                )
                result = selected_video["result"]
                export_path = Path(
                    result["csv_path"]
                    if export_kind == "Prediction records (CSV)"
                    else result["summary_json"]
                )
                if export_path.is_file():
                    st.download_button(
                        "Download artifact",
                        data=export_path.read_bytes(),
                        file_name=export_path.name,
                        mime="text/csv" if export_path.suffix == ".csv" else "application/json",
                        key=f"studio_download_{batch['report_id']}",
                    )
                else:
                    st.warning("The selected export file is no longer available.")
            else:
                st.caption("Run an analysis to enable downloads.")

    with canvas_column:
        st.html('<div class="studio-canvas-kicker">DATA CANVAS</div>')
        workspace_view = st.segmented_control(
            "Workspace view",
            ["Overview", "Observations", "Timeline"],
            default="Overview",
            key="studio_workspace_view",
            label_visibility="collapsed",
            width="stretch",
        )
        if not batch or not batch.get("videos"):
            st.info("No active analysis. Use Analyze Video below to upload consented footage.")
        elif workspace_view == "Observations" and selected_video is not None:
            predictions = pd.read_csv(selected_video["result"]["csv_path"])
            filtered_predictions = predictions
            if prediction_filter and prediction_filter != "All" and "prediction" in predictions:
                filtered_predictions = filtered_predictions[
                    filtered_predictions["prediction"].str.casefold()
                    == prediction_filter.casefold()
                ]
            if not include_uncertain and "prediction" in filtered_predictions:
                filtered_predictions = filtered_predictions[
                    filtered_predictions["prediction"].str.casefold() != "uncertain"
                ]
            if "confidence" in filtered_predictions:
                confidence_values = pd.to_numeric(
                    filtered_predictions["confidence"],
                    errors="coerce",
                ).fillna(0)
                filtered_predictions = filtered_predictions[
                    confidence_values >= confidence_floor
                ]
            st.caption(
                f"{len(filtered_predictions):,} of {len(predictions):,} face observations"
            )
            st.dataframe(filtered_predictions, width="stretch", hide_index=True)
        else:
            group_summaries = batch["group_summaries"]
            if workspace_view == "Timeline":
                group_position = st.selectbox(
                    "Time group",
                    range(len(group_summaries)),
                    format_func=lambda position: (
                        f"Group {group_summaries[position]['group_number']} · "
                        f"{group_summaries[position]['source_count']} source(s)"
                    ),
                    key=f"studio_timeline_group_{batch['report_id']}",
                )
            else:
                group_position = 0
            group_summary = group_summaries[group_position]
            timeline = pd.DataFrame(group_summary["timeline"])
            _render_studio_timeline(
                timeline,
                f"Group {group_summary['group_number']} · visible-behavior estimates",
            )
            if workspace_view == "Overview":
                st.caption(
                    "Overview shows the first time group. Select Timeline for another group "
                    "or Observations to inspect filtered face-level records."
                )

    return sampling_fps, confidence_threshold, min_quality_score, min_sharpness


batch_result = st.session_state.get("analysis_batch_result")
sampling_fps, confidence_threshold, min_quality_score, min_sharpness = (
    _render_studio_workspace(
        batch_result,
        assets_ready=assets_ready,
        settings=settings,
    )
)
st.warning(
    "This system estimates observable visual cues; it does not prove internal attention. "
    "It does not perform face recognition, student naming, or persistent identity tracking."
)

workflow_labels = {
    "Analyze Video": "Analyze",
    "Results": "Results",
    "Timeline": "Timeline",
    "Teacher Report": "Report",
    "Compare Lessons": "Compare",
    "Model Evaluation": "Evaluation",
    "Limitations": "Limits",
}
workflow_options = [workflow_labels[workflow] for workflow in WORKFLOWS]
selected_workflow_label = workflow_labels[selected_workflow]
workflow_label = st.segmented_control(
    "Workflow",
    workflow_options,
    default=selected_workflow_label,
    key="workflow_switcher_v2",
    label_visibility="collapsed",
    width="stretch",
    wrap=True,
)
if workflow_label is None:
    workflow_label = selected_workflow_label
workflow_view = next(
    workflow
    for workflow in WORKFLOWS
    if workflow_labels[workflow] == workflow_label
)
st.session_state["selected_workflow"] = workflow_view
st.html(f'<div class="studio-inspector-heading">WORKFLOW / {workflow_view.upper()}</div>')

if workflow_view == "Analyze Video":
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
            run_dir = None
            run_temp_directory = None
            try:
                run_temp_directory = tempfile.TemporaryDirectory(
                    prefix="attentiveness_run_"
                )
                run_dir = Path(run_temp_directory.name)
                progress = st.progress(0.0, text="Processing uploaded footage…")
                video_results = []
                source_timeline_rows = []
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
                    source_timeline_rows.append(
                        json.loads(pd.read_csv(result.window_summary_csv).to_json(orient="records"))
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
                                    "quality_score": record["quality_score"],
                                    "confidence": record["confidence"],
                                }
                                for record in result.records
                            ],
                            "frames": result.frame_stats,
                        }
                    )
                group_summaries = []
                group_for_video = {}
                group_offsets = {}
                for group_number, group_indices in enumerate(groups, start=1):
                    starts = [video_results[index]["start_time"] for index in group_indices]
                    durations = [
                        float(video_results[index]["duration_seconds"])
                        for index in group_indices
                    ]
                    can_align = all(start is not None for start in starts) and all(
                        duration > 0 for duration in durations
                    )
                    if can_align:
                        group_start = min(starts)
                        offsets = [
                            (start - group_start).total_seconds()
                            for start in starts
                        ]
                        timeline_rows = build_group_timeline(
                            video_results,
                            group_indices,
                            window_seconds=settings.runtime.window_seconds,
                        )
                    else:
                        offsets = [0.0 for _ in group_indices]
                        timeline_rows = []
                        for index in group_indices:
                            if len(group_indices) != 1:
                                raise ValueError(
                                    "A group with multiple clips is missing usable timestamps."
                                )
                            timeline_rows = [
                                {**row, "video_sources": 1}
                                for row in source_timeline_rows[index]
                            ]
                    for index, offset in zip(group_indices, offsets, strict=True):
                        group_for_video[index] = group_number
                        group_offsets[index] = offset
                        video_results[index].pop("observations")
                        video_results[index].pop("frames")
                    group_duration = max(
                        (
                            offset + float(video_results[index]["duration_seconds"])
                            for index, offset in zip(group_indices, offsets, strict=True)
                        ),
                        default=0.0,
                    )
                    group_summaries.append(
                        {
                            "group_number": group_number,
                            "source_count": len(group_indices),
                            "duration_seconds": group_duration,
                            "timeline": timeline_rows,
                        }
                    )
                previous_batch = st.session_state.get("analysis_batch_result")
                created_at_utc = datetime.now(timezone.utc)
                new_batch = {
                    "videos": video_results,
                    "groups": groups,
                    "group_summaries": group_summaries,
                    "group_for_video": group_for_video,
                    "group_offsets": group_offsets,
                    "events": [],
                    "report_id": uuid4().hex,
                    "created_at_utc": created_at_utc.isoformat(),
                    "lesson_title": (
                        "Lesson analysis — "
                        f"{created_at_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}"
                    ),
                    "settings": {
                        "frame_sampling_fps": sampling_fps,
                        "window_seconds": settings.runtime.window_seconds,
                        "confidence_threshold": confidence_threshold,
                        "min_quality_score": min_quality_score,
                        "min_sharpness": min_sharpness,
                    },
                    "temp_dir": str(run_dir),
                    "temp_directory": run_temp_directory,
                }
                if previous_batch:
                    _remove_batch_temp_files(previous_batch)
                st.session_state["analysis_batch_result"] = new_batch
                progress.progress(1.0, text="Analysis complete")
                st.success(
                    f"Analysis completed for {len(video_results)} footage item(s). "
                    "Open Results, Timeline, Teacher Report, or Compare Lessons."
                )
            except Exception as exc:
                cleanup_error = None
                if run_temp_directory is not None:
                    try:
                        run_temp_directory.cleanup()
                    except OSError as cleanup_exc:
                        cleanup_error = cleanup_exc
                if cleanup_error is not None:
                    st.error(f"Could not remove failed run's temporary files: {cleanup_error}")
                st.error(f"Video batch analysis failed: {exc}")

elif workflow_view == "Results":
    batch_result = st.session_state.get("analysis_batch_result")
    if batch_result:
        if st.button("Clear analysis and remove temporary files", key="clear_analysis"):
            try:
                _remove_batch_temp_files(batch_result)
                st.session_state.pop("analysis_batch_result", None)
                st.rerun()
            except OSError as exc:
                st.error(f"Could not remove temporary analysis files: {exc}")
        st.caption(
            "Analysis files remain in a temporary server directory while this result is active. "
            "Use Clear analysis to remove them; downloaded copies are yours to keep."
        )
        video_results = batch_result["videos"]
        selected_video = st.selectbox(
            "Individual footage",
            range(len(video_results)),
            format_func=lambda index: video_results[index]["name"],
            key=f"individual_results_video_{batch_result['report_id']}",
        )
        _show_results(video_results[selected_video]["result"])
    else:
        st.info("Upload and analyze footage from the Analyze Video tab first.")

elif workflow_view == "Timeline":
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
                key=f"timeline_view_{batch_result['report_id']}",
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
                key=f"individual_timeline_video_{batch_result['report_id']}",
            )
            video = video_results[selected_video]
            group_number = batch_result["group_for_video"][selected_video]
            timeline = pd.read_csv(video["result"]["window_summary_csv"])
            _render_timeline(
                timeline,
                batch=batch_result,
                group_number=group_number,
                offset_seconds=batch_result["group_offsets"][selected_video],
                duration_seconds=float(video["duration_seconds"]),
                form_key=f"{batch_result['report_id']}_video_{selected_video}",
            )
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
                key=f"timeline_group_{batch_result['report_id']}",
            )
            group_number = time_groups[selected_group_position][0]
            group_summary = batch_result["group_summaries"][group_number - 1]
            group_timeline = pd.DataFrame(group_summary["timeline"])
            if group_timeline.empty:
                st.info("No timeline windows were generated for this group.")
            else:
                st.subheader(f"Cumulative analysis — Group {group_number}")
                _render_timeline(
                    group_timeline,
                    batch=batch_result,
                    group_number=group_number,
                    offset_seconds=0.0,
                    duration_seconds=float(group_summary["duration_seconds"]),
                    form_key=f"{batch_result['report_id']}_group_{group_number}",
                )
    else:
        st.info("Upload and analyze footage from the Analyze Video tab first.")

elif workflow_view == "Teacher Report":
    batch_result = st.session_state.get("analysis_batch_result")
    if batch_result:
        title_key = f"lesson_title_{batch_result['report_id']}"
        lesson_title = st.text_input(
            "Lesson title",
            value=batch_result["lesson_title"],
            key=title_key,
        )
        batch_result["lesson_title"] = lesson_title
        report = _build_aggregate_export(batch_result, lesson_title)
        st.caption(
            "This portable report contains time-window aggregates and teacher-added events only. "
            "Existing per-face and annotated-video downloads remain available in Results."
        )
        report_json = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        st.download_button(
            "Download aggregate lesson JSON",
            data=report_json,
            file_name="lesson_aggregate_report.json",
            mime="application/json",
            key=f"download_aggregate_json_{batch_result['report_id']}",
        )
        st.download_button(
            "Download printable lesson report",
            data=render_aggregate_html(report),
            file_name="lesson_reflection_report.html",
            mime="text/html",
            key=f"download_lesson_html_{batch_result['report_id']}",
        )
    else:
        st.info("Analyze lesson footage before creating a teacher report.")

elif workflow_view == "Compare Lessons":
    st.subheader("Compare aggregate lesson reports")
    batch_result = st.session_state.get("analysis_batch_result")
    comparison_reports = st.session_state["comparison_reports"]
    if batch_result:
        current_report = _build_aggregate_export(
            batch_result,
            batch_result["lesson_title"],
        )
        if st.button(
            "Add current lesson to comparison list",
            key=f"add_comparison_{batch_result['report_id']}",
        ):
            existing = next(
                (
                    index
                    for index, report in enumerate(comparison_reports)
                    if report["report_id"] == current_report["report_id"]
                ),
                None,
            )
            if existing is None:
                comparison_reports.append(current_report)
            else:
                comparison_reports[existing] = current_report
            st.success("Aggregate lesson snapshot added to this session's comparison list.")

    upload_key = f"comparison_report_upload_{st.session_state['comparison_upload_epoch']}"
    uploaded_reports = st.file_uploader(
        "Import previously downloaded aggregate JSON reports",
        type=["json"],
        accept_multiple_files=True,
        key=upload_key,
    )
    for uploaded_report in uploaded_reports or []:
        try:
            imported = load_aggregate_report(uploaded_report.getvalue())
        except ValueError as exc:
            st.error(f"{uploaded_report.name}: {exc}")
            continue
        if not any(report["report_id"] == imported["report_id"] for report in comparison_reports):
            comparison_reports.append(imported)

    if st.button("Clear comparison list", key="clear_comparison_list"):
        comparison_reports.clear()
        st.session_state["comparison_upload_epoch"] += 1
        st.rerun()

    if len(comparison_reports) < 2:
        st.info(
            "Add the current lesson and/or import a previously downloaded aggregate JSON report. "
            "The comparison list exists only in this app session."
        )
    else:
        selected_reports = st.multiselect(
            "Choose exactly two lesson reports",
            range(len(comparison_reports)),
            format_func=lambda index: _comparison_report_label(index, comparison_reports),
            key="selected_comparison_reports",
        )
        if len(selected_reports) != 2:
            st.info("Select two lesson reports to compare.")
        else:
            chosen = [comparison_reports[index] for index in selected_reports]
            selected_groups = []
            group_cols = st.columns(2)
            for position, report in enumerate(chosen):
                group_position = group_cols[position].selectbox(
                    f"Time group for {report['lesson_title']}",
                    range(len(report["groups"])),
                    format_func=lambda index, report=report: (
                        f"Group {report['groups'][index]['group_number']} "
                        f"({report['groups'][index]['source_count']} source(s))"
                    ),
                    key=f"compare_group_{report['report_id']}",
                )
                selected_groups.append(report["groups"][group_position])
            if chosen[0]["settings"] != chosen[1]["settings"]:
                st.warning(
                    "These analyses used different processing settings. Interpret differences "
                    "cautiously; this comparison does not control for those changes."
                )
            st.caption(
                "Timelines are aligned by elapsed time from each selected group’s start. "
                "No people are matched between recordings."
            )
            attentive_figure = go.Figure()
            coverage_figure = go.Figure()
            export_groups = []
            export_events = []
            for position, (report, group) in enumerate(zip(chosen, selected_groups, strict=True)):
                rows = group["timeline"]
                x_values = [row["start_time_seconds"] for row in rows]
                label = f"{report['lesson_title']} — Group {group['group_number']}"
                attentive_figure.add_trace(
                    go.Scatter(
                        x=x_values,
                        y=[row["attentive_rate_reliable_only"] for row in rows],
                        mode="lines+markers",
                        name=label,
                    )
                )
                coverage_figure.add_trace(
                    go.Scatter(
                        x=x_values,
                        y=[row["prediction_coverage"] for row in rows],
                        mode="lines+markers",
                        name=label,
                    )
                )
                new_group_number = position + 1
                export_groups.append(
                    {
                        **group,
                        "group_number": new_group_number,
                        "lesson_title": report["lesson_title"],
                    }
                )
                for event in report["events"]:
                    if event["group_number"] == group["group_number"]:
                        export_events.append(
                            {
                                **event,
                                "group_number": new_group_number,
                                "label": f"{report['lesson_title']}: {event['label']}",
                            }
                        )
            attentive_figure.update_layout(
                title="Attentive-looking share of reliable observations",
                xaxis_title="Elapsed time (seconds)",
                yaxis_title="Percentage",
                yaxis={"range": [0, 100]},
            )
            coverage_figure.update_layout(
                title="Prediction coverage",
                xaxis_title="Elapsed time (seconds)",
                yaxis_title="Reliable observations (%)",
                yaxis={"range": [0, 100]},
            )
            st.plotly_chart(attentive_figure, width="stretch")
            st.plotly_chart(coverage_figure, width="stretch")
            comparison_export = create_aggregate_report(
                lesson_title=f"Lesson comparison: {chosen[0]['lesson_title']} vs "
                f"{chosen[1]['lesson_title']}",
                report_id=uuid4().hex,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                settings={},
                groups=export_groups,
                events=export_events,
            )
            st.download_button(
                "Download comparison report",
                data=render_aggregate_html(comparison_export),
                file_name="lesson_comparison.html",
                mime="text/html",
                key="download_comparison_html",
            )

elif workflow_view == "Model Evaluation":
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

elif workflow_view == "Limitations":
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

st.html('<div class="studio-inspector-heading">REFERENCE / DOCUMENTATION</div>')
with st.expander("How to interpret the estimates"):
    st.write(
        "Attentive-looking and inattentive-looking labels are predictions from visible cues, "
        "not measures of a learner's internal state. Uncertain observations are excluded from "
        "reliable-prediction percentages, and counts describe face observations rather than "
        "unique students."
    )
with st.expander("Model validation and scope"):
    st.write(
        "The model was trained and evaluated with processed feature data. Row-wise test metrics "
        "do not establish generalization to unseen participants, webcam conditions, or classroom "
        "video. Review the Model Evaluation and Limitations workflows before interpreting results."
    )
with st.expander("Privacy and handling"):
    st.write(
        "Use footage only with appropriate consent. The app does not identify or name students "
        "or persist cross-frame identities. Analysis artifacts are temporary for the current "
        "session; use the Results workflow to remove the active run when finished."
    )
