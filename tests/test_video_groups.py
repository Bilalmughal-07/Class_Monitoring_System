from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.pipeline.video_groups import (
    VideoInterval,
    build_group_timeline,
    group_overlapping_videos,
)
from src.pipeline.video_processor import read_video_creation_time


def _time(hour: int, minute: int = 0) -> datetime:
    return datetime(2026, 12, 6, hour, minute, tzinfo=timezone.utc)


def test_groups_videos_by_overlapping_recording_intervals():
    videos = [
        VideoInterval(0, _time(10), 120),
        VideoInterval(1, _time(10, 1), 120),
        VideoInterval(2, _time(11), 120),
        VideoInterval(3, _time(11, 1), 120),
        VideoInterval(4, _time(12), 60),
        VideoInterval(5, _time(13), 60),
    ]

    assert group_overlapping_videos(videos) == [[0, 1], [2, 3], [4], [5]]


def test_touching_video_intervals_are_not_grouped_and_missing_times_are_singles():
    videos = [
        VideoInterval(0, _time(10), 60),
        VideoInterval(1, _time(10, 1), 60),
        VideoInterval(2, None, 60),
    ]

    assert group_overlapping_videos(videos) == [[0], [1], [2]]


def test_overlap_components_include_transitively_overlapping_videos():
    videos = [
        VideoInterval(0, _time(10), 120),
        VideoInterval(1, _time(10, 1), 120),
        VideoInterval(2, _time(10, 2), 120),
    ]

    assert group_overlapping_videos(videos) == [[0, 1, 2]]


def test_group_timeline_pools_observations_at_aligned_times():
    videos = [
        {
            "start_time": _time(10),
            "duration_seconds": 120,
            "observations": [
                {
                    "timestamp_ms": 1000,
                    "prediction": "Attentive",
                    "quality_score": 0.8,
                    "confidence": 0.9,
                },
                {"timestamp_ms": 2000, "prediction": "Uncertain"},
            ],
            "frames": [
                {"timestamp_ms": 1000, "usable_faces": 1, "visible_faces": 2},
                {"timestamp_ms": 2000, "usable_faces": 0, "visible_faces": 1},
            ],
        },
        {
            "start_time": _time(10) + timedelta(seconds=30),
            "duration_seconds": 60,
            "observations": [
                {
                    "timestamp_ms": 1000,
                    "prediction": "Inattentive",
                    "quality_score": 0.4,
                    "confidence": 0.7,
                },
            ],
            "frames": [
                {"timestamp_ms": 1000, "usable_faces": 1, "visible_faces": 1},
            ],
        },
    ]

    rows = build_group_timeline(videos, [0, 1], window_seconds=60)

    assert len(rows) == 2
    assert rows[0]["video_sources"] == 2
    assert rows[0]["face_observations"] == 3
    assert rows[0]["attentive_observations"] == 1
    assert rows[0]["inattentive_observations"] == 1
    assert rows[0]["uncertain_observations"] == 1
    assert rows[0]["prediction_coverage"] == 200 / 3
    assert rows[0]["frames_sampled"] == 3
    assert rows[0]["frames_without_usable_faces"] == 1
    assert rows[0]["average_visible_faces"] == 4 / 3
    assert rows[0]["average_face_quality_score"] == pytest.approx(0.6)
    assert rows[1]["video_sources"] == 2
    assert rows[1]["face_observations"] == 0


def test_video_creation_time_reads_embedded_container_tag(monkeypatch):
    class FakeContainer:
        metadata = {"creation_time": "2026-12-06T10:15:00+02:00"}
        streams = SimpleNamespace(video=[SimpleNamespace(metadata={})])

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

    monkeypatch.setattr("src.pipeline.video_processor.av.open", lambda path: FakeContainer())

    assert read_video_creation_time("sample.mp4") == datetime(
        2026, 12, 6, 8, 15, tzinfo=timezone.utc
    )


def test_invalid_video_creation_time_is_ignored(monkeypatch):
    class FakeContainer:
        metadata = {"creation_time": "not-a-timestamp"}
        streams = SimpleNamespace(video=[])

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

    monkeypatch.setattr("src.pipeline.video_processor.av.open", lambda path: FakeContainer())

    assert read_video_creation_time("sample.mp4") is None


def test_timezone_naive_video_creation_time_is_assumed_utc(monkeypatch):
    class FakeContainer:
        metadata = {"creation_time": "2026-12-06T10:15:00"}
        streams = SimpleNamespace(video=[])

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback

    monkeypatch.setattr("src.pipeline.video_processor.av.open", lambda path: FakeContainer())

    assert read_video_creation_time("sample.mp4") == datetime(
        2026, 12, 6, 10, 15, tzinfo=timezone.utc
    )
