"""Time-overlap grouping and aggregate timelines for multiple video sources."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil
from typing import Any


@dataclass(frozen=True)
class VideoInterval:
    index: int
    start_time: datetime | None
    duration_seconds: float


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def group_overlapping_videos(videos: list[VideoInterval]) -> list[list[int]]:
    """Return connected groups of videos with known, overlapping time intervals."""

    timed = sorted(
        (video for video in videos if video.start_time is not None and video.duration_seconds > 0),
        key=lambda video: (_as_utc(video.start_time), video.index),
    )
    groups: list[tuple[datetime | None, list[int]]] = []
    current: list[int] = []
    current_end: datetime | None = None
    current_start: datetime | None = None

    for video in timed:
        start = _as_utc(video.start_time)
        interval_end = start + timedelta(seconds=video.duration_seconds)
        if current and current_end is not None and start < current_end:
            current.append(video.index)
            current_end = max(current_end, interval_end)
        else:
            if current:
                groups.append((current_start, current))
            current = [video.index]
            current_start = start
            current_end = interval_end
    if current:
        groups.append((current_start, current))

    timed_indices = {video.index for video in timed}
    groups.extend(
        (None, [video.index])
        for video in videos
        if video.index not in timed_indices
    )
    groups.sort(
        key=lambda item: (
            item[0] is None,
            item[0] or datetime.max.replace(tzinfo=timezone.utc),
            item[1][0],
        )
    )
    return [indices for _, indices in groups]


def build_group_timeline(
    videos: list[dict[str, Any]],
    group_indices: list[int],
    *,
    window_seconds: float,
) -> list[dict[str, Any]]:
    """Pool per-face observations into elapsed-time windows for overlapping videos."""

    group_videos = [videos[index] for index in group_indices]
    starts = [_as_utc(video["start_time"]) for video in group_videos]
    group_start = min(starts)
    offsets = [
        (start - group_start).total_seconds()
        for start in starts
    ]
    clip_ends = [
        offset + float(video["duration_seconds"])
        for offset, video in zip(offsets, group_videos, strict=True)
    ]
    duration = max(clip_ends, default=0.0)
    window_count = ceil(duration / window_seconds) if duration else 0
    counts = [
        {
            "attentive": 0,
            "inattentive": 0,
            "uncertain": 0,
            "quality_sum": 0.0,
            "quality_count": 0,
            "confidence_sum": 0.0,
            "confidence_count": 0,
            "frames_sampled": 0,
            "frames_with_usable_faces": 0,
            "visible_faces": 0,
        }
        for _ in range(window_count)
    ]

    for offset, video in zip(offsets, group_videos, strict=True):
        for record in video["observations"]:
            elapsed = offset + float(record["timestamp_ms"]) / 1000
            window_id = min(int(elapsed // window_seconds), window_count - 1)
            prediction = str(record["prediction"]).lower()
            if prediction in counts[window_id]:
                counts[window_id][prediction] += 1
                quality = record.get("quality_score")
                if quality is not None:
                    counts[window_id]["quality_sum"] += float(quality)
                    counts[window_id]["quality_count"] += 1
                confidence = record.get("confidence")
                if confidence is not None:
                    counts[window_id]["confidence_sum"] += float(confidence)
                    counts[window_id]["confidence_count"] += 1

        for frame in video.get("frames", []):
            elapsed = offset + float(frame["timestamp_ms"]) / 1000
            window_id = min(int(elapsed // window_seconds), window_count - 1)
            counts[window_id]["frames_sampled"] += 1
            counts[window_id]["frames_with_usable_faces"] += int(frame["usable_faces"] > 0)
            counts[window_id]["visible_faces"] += int(frame["visible_faces"])

    rows = []
    for window_id, values in enumerate(counts):
        start = window_id * window_seconds
        end = min(duration, start + window_seconds)
        observations = values["attentive"] + values["inattentive"] + values["uncertain"]
        reliable = values["attentive"] + values["inattentive"]
        frames_sampled = values["frames_sampled"]
        frames_without_usable = frames_sampled - values["frames_with_usable_faces"]
        active_sources = sum(
            offset < end and clip_end > start
            for offset, clip_end in zip(offsets, clip_ends, strict=True)
        )
        rows.append(
            {
                "window_id": window_id,
                "start_time_seconds": start,
                "end_time_seconds": end,
                "start_time": _format_elapsed(start),
                "end_time": _format_elapsed(end),
                "video_sources": active_sources,
                "face_observations": observations,
                "attentive_observations": values["attentive"],
                "inattentive_observations": values["inattentive"],
                "uncertain_observations": values["uncertain"],
                "reliable_observations": reliable,
                "frames_sampled": frames_sampled,
                "frames_with_usable_faces": values["frames_with_usable_faces"],
                "frames_without_usable_faces": frames_without_usable,
                "frames_with_no_usable_face_percentage": (
                    100 * frames_without_usable / frames_sampled if frames_sampled else None
                ),
                "average_visible_faces": (
                    values["visible_faces"] / frames_sampled if frames_sampled else None
                ),
                "average_face_quality_score": (
                    values["quality_sum"] / values["quality_count"]
                    if values["quality_count"]
                    else None
                ),
                "average_confidence": (
                    values["confidence_sum"] / values["confidence_count"]
                    if values["confidence_count"]
                    else None
                ),
                "attentive_percentage": (
                    100 * values["attentive"] / observations if observations else None
                ),
                "inattentive_percentage": (
                    100 * values["inattentive"] / observations if observations else None
                ),
                "uncertain_percentage": (
                    100 * values["uncertain"] / observations if observations else None
                ),
                "prediction_coverage": 100 * reliable / observations if observations else None,
                "attentive_rate_reliable_only": (
                    100 * values["attentive"] / reliable if reliable else None
                ),
            }
        )
    return rows


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
