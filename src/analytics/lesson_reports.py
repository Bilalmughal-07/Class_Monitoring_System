"""Portable aggregate-only lesson reports for download and later comparison."""

from __future__ import annotations

import html
import json
import math
from datetime import datetime
from typing import Any

REPORT_FORMAT = "class-monitoring-aggregate-report"
REPORT_VERSION = 1
COUNT_FIELDS = (
    "video_sources",
    "face_observations",
    "attentive_observations",
    "inattentive_observations",
    "uncertain_observations",
    "reliable_observations",
    "frames_sampled",
    "frames_with_usable_faces",
    "frames_without_usable_faces",
)
PERCENTAGE_FIELDS = (
    "frames_with_no_usable_face_percentage",
    "attentive_percentage",
    "inattentive_percentage",
    "uncertain_percentage",
    "prediction_coverage",
    "attentive_rate_reliable_only",
)
TIMELINE_FIELDS = (
    "window_id",
    "start_time_seconds",
    "end_time_seconds",
    "start_time",
    "end_time",
    "video_sources",
    "face_observations",
    "attentive_observations",
    "inattentive_observations",
    "uncertain_observations",
    "reliable_observations",
    "frames_sampled",
    "frames_with_usable_faces",
    "frames_without_usable_faces",
    "frames_with_no_usable_face_percentage",
    "average_visible_faces",
    "average_face_quality_score",
    "average_confidence",
    "attentive_percentage",
    "inattentive_percentage",
    "uncertain_percentage",
    "prediction_coverage",
    "attentive_rate_reliable_only",
)


def create_aggregate_report(
    *,
    lesson_title: str,
    report_id: str,
    created_at_utc: str,
    settings: dict[str, Any],
    groups: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create an export containing only time-window aggregates and teacher markers."""

    return {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "report_id": report_id,
        "lesson_title": lesson_title.strip() or "Lesson analysis",
        "created_at_utc": created_at_utc,
        "settings": {
            key: settings[key]
            for key in (
                "frame_sampling_fps",
                "window_seconds",
                "confidence_threshold",
                "min_quality_score",
                "min_sharpness",
            )
            if key in settings
        },
        "groups": [
            {
                "group_number": int(group["group_number"]),
                "lesson_title": str(group.get("lesson_title", lesson_title)),
                "source_count": int(group["source_count"]),
                "duration_seconds": float(group["duration_seconds"]),
                "timeline": [
                    {field: _json_value(row.get(field)) for field in TIMELINE_FIELDS}
                    for row in group["timeline"]
                ],
            }
            for group in groups
        ],
        "events": [
            {
                "group_number": int(event["group_number"]),
                "elapsed_seconds": float(event["elapsed_seconds"]),
                "label": str(event["label"]),
                "note": str(event.get("note", "")),
            }
            for event in events
        ],
        "limitations": [
            "Results are camera-level visual-behavior proxies, not proof of internal attention.",
            "Face observations are not unique-person counts and may include the same person in "
            "multiple views.",
            "Coverage is the share of face observations classified reliably; "
            "uncertain observations "
            "are not counted as attentive or inattentive.",
            "Teacher-added lesson events describe context and do not establish causation.",
        ],
    }


def load_aggregate_report(content: str | bytes) -> dict[str, Any]:
    """Parse and validate a previously downloaded aggregate report."""

    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read aggregate report JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Aggregate report must contain a JSON object.")
    if payload.get("format") != REPORT_FORMAT or payload.get("version") != REPORT_VERSION:
        raise ValueError("Unsupported aggregate report format or version.")
    if not isinstance(payload.get("report_id"), str) or not payload["report_id"]:
        raise ValueError("Aggregate report is missing its report ID.")
    if not isinstance(payload.get("lesson_title"), str):
        raise ValueError("Aggregate report is missing its lesson title.")
    if not isinstance(payload.get("settings"), dict):
        raise ValueError("Aggregate report settings must be an object.")
    if not isinstance(payload.get("created_at_utc"), str):
        raise ValueError("Aggregate report is missing its creation timestamp.")
    try:
        datetime.fromisoformat(payload["created_at_utc"])
    except ValueError as exc:
        raise ValueError("Aggregate report creation timestamp must be ISO 8601.") from exc
    groups = payload.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Aggregate report must contain at least one time group.")

    group_numbers = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Each aggregate time group must be an object.")
        group_number = group.get("group_number")
        if not isinstance(group_number, int) or isinstance(group_number, bool):
            raise ValueError("Each aggregate time group must have an integer group number.")
        if group_number < 1 or group_number in group_numbers:
            raise ValueError("Aggregate time group numbers must be unique positive integers.")
        group_numbers.add(group_number)
        if (
            not isinstance(group.get("source_count"), int)
            or isinstance(group["source_count"], bool)
            or group["source_count"] < 1
        ):
            raise ValueError("Each aggregate time group must have a positive source count.")
        if not isinstance(group.get("duration_seconds"), (int, float)):
            raise ValueError("Each aggregate time group must have a numeric duration.")
        if not math.isfinite(float(group["duration_seconds"])) or group["duration_seconds"] < 0:
            raise ValueError("Each aggregate time group duration must be finite and non-negative.")
        if not isinstance(group.get("timeline"), list):
            raise ValueError("Each aggregate time group must contain a timeline.")
        for row in group["timeline"]:
            if not isinstance(row, dict):
                raise ValueError("Aggregate timeline rows must be objects.")
            if any(field not in row for field in TIMELINE_FIELDS):
                raise ValueError("Aggregate timeline row is missing required fields.")
            if not isinstance(row["start_time_seconds"], (int, float)) or not isinstance(
                row["end_time_seconds"], (int, float)
            ):
                raise ValueError("Aggregate timeline times must be numeric.")
            if not math.isfinite(float(row["start_time_seconds"])) or not math.isfinite(
                float(row["end_time_seconds"])
            ):
                raise ValueError("Aggregate timeline times must be finite.")
            if (
                row["start_time_seconds"] < 0
                or row["end_time_seconds"] < row["start_time_seconds"]
                or not isinstance(row["start_time"], str)
                or not isinstance(row["end_time"], str)
            ):
                raise ValueError("Aggregate timeline window bounds are invalid.")
            for field in COUNT_FIELDS:
                value = row[field]
                if value is not None and (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or value < 0
                ):
                    raise ValueError(f"Aggregate timeline count '{field}' is invalid.")
            for field in PERCENTAGE_FIELDS:
                value = row[field]
                if value is not None and (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    or not 0 <= value <= 100
                ):
                    raise ValueError(f"Aggregate timeline percentage '{field}' is invalid.")
    events = payload.get("events", [])
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        raise ValueError("Aggregate report events must be a list of objects.")
    valid_group_numbers = {group["group_number"] for group in groups}
    for event in events:
        event_group = event.get("group_number")
        if (
            not isinstance(event_group, int)
            or isinstance(event_group, bool)
            or event_group not in valid_group_numbers
        ):
            raise ValueError("Each event must refer to a time group in this report.")
        if not isinstance(event.get("elapsed_seconds"), (int, float)) or not math.isfinite(
            float(event["elapsed_seconds"])
        ):
            raise ValueError("Each event must have a finite elapsed time.")
        group = next(group for group in groups if group["group_number"] == event_group)
        if not 0 <= event["elapsed_seconds"] <= group["duration_seconds"]:
            raise ValueError("Each event must fall within its time group's duration.")
        if not isinstance(event.get("label"), str) or not isinstance(event.get("note", ""), str):
            raise ValueError("Event labels and notes must be text.")
    return payload


def render_aggregate_html(report: dict[str, Any]) -> str:
    """Render a self-contained, printable HTML report."""

    title = html.escape(report["lesson_title"])
    created = html.escape(report.get("created_at_utc", ""))
    groups_html = []
    events = report.get("events", [])
    for group in report["groups"]:
        group_number = int(group["group_number"])
        group_title = html.escape(str(group.get("lesson_title", report["lesson_title"])))
        group_events = [
            event for event in events if int(event["group_number"]) == group_number
        ]
        timeline = group["timeline"]
        rows = "".join(
            "<tr>"
            f"<td>{html.escape(str(row['start_time']))}–{html.escape(str(row['end_time']))}</td>"
            f"<td>{_display_value(row['face_observations'])}</td>"
            f"<td>{_display_value(row['attentive_rate_reliable_only'])}</td>"
            f"<td>{_display_value(row['prediction_coverage'])}</td>"
            f"<td>{_display_value(row['uncertain_percentage'])}</td>"
            f"<td>{_display_value(row['frames_sampled'])}</td>"
            f"<td>{_display_value(row['frames_without_usable_faces'])}</td>"
            f"<td>{_format_score(row['average_face_quality_score'])}</td>"
            f"<td>{_display_value(row['video_sources'])}</td>"
            "</tr>"
            for row in timeline
        )
        event_rows = "".join(
            "<li>"
            f"<strong>{html.escape(event['label'])}</strong> "
            f"at {_format_elapsed(float(event['elapsed_seconds']))}"
            f"{': ' + html.escape(event['note']) if event['note'] else ''}"
            "</li>"
            for event in group_events
        )
        groups_html.append(
            f"<section><h2>{group_title} — Time group {group_number}</h2>"
            f"<p>{int(group['source_count'])} camera source(s), "
            f"{_format_elapsed(float(group['duration_seconds']))} duration</p>"
            f"{_render_chart(timeline, group_events)}"
            "<table><thead><tr><th>Elapsed window</th><th>Face observations</th>"
            "<th>Attentive-looking among reliable</th><th>Coverage</th>"
            "<th>Uncertain</th><th>Frames sampled</th><th>Frames with no usable face</th>"
            "<th>Average face quality</th><th>Active video sources</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            f"<h3>Lesson events</h3><ul>{event_rows or '<li>None recorded</li>'}</ul></section>"
        )
    limitations = "".join(f"<li>{html.escape(item)}</li>" for item in report["limitations"])
    return (
        "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
        f"<title>{title} — Lesson reflection</title>"
        "<style>"
        "body{font:16px/1.5 system-ui,sans-serif;color:#172033;max-width:1100px;"
        "margin:40px auto;padding:0 24px;background:#f7f9fc}"
        "h1,h2{color:#19324f}.card,section{background:white;border:1px solid #dfe6ef;"
        "border-radius:12px;padding:20px;margin:18px 0}"
        "table{border-collapse:collapse;width:100%;font-size:14px}"
        "th,td{text-align:left;padding:9px;border-bottom:1px solid #e6ebf2}"
        "th{background:#f0f4f8}.muted{color:#5d6b7b}.chart{width:100%;height:auto}"
        "svg text{font:12px system-ui,sans-serif;fill:#536274}"
        "@media print{body{background:white;margin:0}.card,section{break-inside:avoid}}"
        "</style><body>"
        f"<h1>{title}</h1><p class=\"muted\">Generated {created}</p>"
        "<div class=\"card\"><strong>Interpretation</strong><p>These are aggregate "
        "camera-level visual estimates. They do not identify people or prove attention. "
        "Lesson events provide context, not causal evidence.</p></div>"
        f"{''.join(groups_html)}"
        f"<section><h2>Limitations</h2><ul>{limitations}</ul></section>"
        "</body></html>"
    )


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _display_value(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.1f}%" if 0 <= value <= 100 else f"{value:.1f}"
    return html.escape(str(value))


def _format_score(value: Any) -> str:
    return "—" if value is None else f"{float(value):.2f}"


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"


def _render_chart(timeline: list[dict[str, Any]], events: list[dict[str, Any]]) -> str:
    width, height, padding = 900, 260, 42
    plot_width, plot_height = width - 2 * padding, height - 2 * padding
    duration = max(
        (float(row["end_time_seconds"]) for row in timeline),
        default=1.0,
    )
    if duration <= 0:
        duration = 1.0
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Timeline of reliable attentive-looking rate and prediction coverage">',
        f'<path d="M {padding} {padding} V {height-padding} H {width-padding}" '
        'fill="none" stroke="#9aa9ba"/>',
    ]
    for value, color, label in (
        ("attentive_rate_reliable_only", "#2864dc", "Attentive-looking among reliable"),
        ("prediction_coverage", "#1a9b79", "Prediction coverage"),
    ):
        points = []
        for row in timeline:
            metric = row.get(value)
            if metric is None:
                continue
            x = padding + plot_width * float(row["start_time_seconds"]) / duration
            y = padding + plot_height * (100 - float(metric)) / 100
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            parts.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
                'stroke-width="3" stroke-linejoin="round"/>'
            )
            parts.append(
                f'<text x="{padding + 12}" y="{padding + 16 * (len(parts) - 1)}">'
                f'<tspan fill="{color}">●</tspan> {label}</text>'
            )
    for event in events:
        x = padding + plot_width * float(event["elapsed_seconds"]) / duration
        label = html.escape(str(event["label"]))
        parts.append(
            f'<path d="M {x:.1f} {padding} V {height-padding}" stroke="#d87922" '
            'stroke-dasharray="5 4"/>'
            f'<text x="{x + 3:.1f}" y="{height-padding-8}">{label}</text>'
        )
    parts.append(
        f'<text x="{padding}" y="{height-8}">00:00</text>'
        f'<text x="{width-padding-55}" y="{height-8}">{_format_elapsed(duration)}</text>'
        "</svg>"
    )
    return "".join(parts)
