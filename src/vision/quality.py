"""Face-observation quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence


@dataclass(frozen=True)
class FaceQuality:
    score: float
    accepted: bool
    reason: str
    bbox: tuple[float, float, float, float]


def assess_face_quality(
    landmarks: Sequence[Any],
    *,
    min_bbox_fraction: float = 0.01,
    min_landmarks: int = 100,
) -> FaceQuality:
    """Return a bounded quality score without storing facial identity data."""

    if len(landmarks) < min_landmarks:
        return FaceQuality(0.0, False, "too_few_landmarks", (0.0, 0.0, 0.0, 0.0))

    def axis(point: Any, name: str) -> float:
        return float(point[name]) if isinstance(point, dict) else float(getattr(point, name))

    xs = [axis(point, "x") for point in landmarks]
    ys = [axis(point, "y") for point in landmarks]
    if not all(isfinite(value) for value in xs + ys):
        return FaceQuality(0.0, False, "non_finite_landmarks", (0.0, 0.0, 0.0, 0.0))

    min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
    min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))
    width = max_x - min_x
    height = max_y - min_y
    area = width * height
    if width <= 0 or height <= 0 or area < min_bbox_fraction:
        return FaceQuality(
            0.0,
            False,
            "face_too_small_or_invalid_bbox",
            (min_x, min_y, width, height),
        )

    # Area is a visibility proxy; cap the score so quality is not a face-size
    # ranking signal. The model still receives only geometry, not identity.
    score = min(1.0, (area / 0.08) ** 0.5)
    return FaceQuality(score, True, "ok", (min_x, min_y, width, height))
