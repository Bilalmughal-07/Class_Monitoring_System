import json

import pytest

from src.analytics.lesson_reports import (
    REPORT_FORMAT,
    REPORT_VERSION,
    create_aggregate_report,
    load_aggregate_report,
    render_aggregate_html,
)


def _report():
    timeline = [
        {
            "window_id": 0,
            "start_time_seconds": 0,
            "end_time_seconds": 60,
            "start_time": "00:00",
            "end_time": "01:00",
            "video_sources": 2,
            "face_observations": 10,
            "attentive_observations": 5,
            "inattentive_observations": 3,
            "uncertain_observations": 2,
            "attentive_percentage": 50.0,
            "inattentive_percentage": 30.0,
            "uncertain_percentage": 20.0,
            "prediction_coverage": 80.0,
            "attentive_rate_reliable_only": 62.5,
        }
    ]
    return create_aggregate_report(
        lesson_title="Lesson <one>",
        report_id="report-1",
        created_at_utc="2026-12-06T00:00:00+00:00",
        settings={"window_seconds": 60, "unused_secret": "not exported"},
        groups=[
            {
                "group_number": 1,
                "source_count": 2,
                "duration_seconds": 60,
                "timeline": timeline,
            }
        ],
        events=[
            {
                "group_number": 1,
                "elapsed_seconds": 30,
                "label": "Question <asked>",
                "note": "<script>alert(1)</script>",
            }
        ],
    )


def test_aggregate_report_round_trips_only_allowed_data():
    report = _report()

    decoded = load_aggregate_report(json.dumps(report))

    assert decoded == report
    assert "unused_secret" not in decoded["settings"]
    assert "temporary_face_id" not in json.dumps(decoded)


def test_aggregate_html_escapes_teacher_supplied_content():
    html_report = render_aggregate_html(_report())

    assert "Lesson &lt;one&gt;" in html_report
    assert "Question &lt;asked&gt;" in html_report
    assert "<asked>" not in html_report
    assert "&lt;script&gt;" in html_report
    assert "<script>" not in html_report
    assert "Prediction coverage" in html_report
    assert "<svg" in html_report


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"format": REPORT_FORMAT, "version": REPORT_VERSION + 1},
        {"format": REPORT_FORMAT, "version": REPORT_VERSION, "groups": []},
    ],
)
def test_aggregate_report_rejects_unsupported_or_incomplete_data(payload):
    with pytest.raises(ValueError):
        load_aggregate_report(json.dumps(payload))


def test_aggregate_report_rejects_event_outside_its_group():
    report = _report()
    report["events"][0]["elapsed_seconds"] = 100

    with pytest.raises(ValueError, match="within its time group"):
        load_aggregate_report(json.dumps(report))


def test_aggregate_report_rejects_invalid_creation_timestamp():
    report = _report()
    report["created_at_utc"] = "not-a-timestamp"

    with pytest.raises(ValueError, match="ISO 8601"):
        load_aggregate_report(json.dumps(report))
