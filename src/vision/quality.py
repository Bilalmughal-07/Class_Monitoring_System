"""Face-observation quality checks."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence

import cv2


@dataclass(frozen=True)
class FaceQuality:
    score: float
    accepted: bool
    reason: str
    bbox: tuple[float, float, float, float]
    sharpness: float | None = None
    raw_sharpness: float | None = None


SHARPNESS_REFERENCE_SIZE = 256
DEFAULT_MIN_SHARPNESS = 20.0


def assess_face_quality(
    landmarks: Sequence[Any],
    *,
    frame_bgr: Any = None,
    min_bbox_fraction: float = 0.01,
    min_landmarks: int = 100,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
) -> FaceQuality:
    """Assess face visibility and sharpness measured on a normalized-size crop."""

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
    base_score = min(1.0, (area / 0.08) ** 0.5)

    # Measure sharpness at a common crop scale to reduce resolution-dependent scores.
    sharpness: float | None = None
    raw_sharpness: float | None = None
    if frame_bgr is not None and getattr(frame_bgr, "shape", None) is not None:
        try:
            h, w = frame_bgr.shape[:2]
            x1 = max(0, int(min_x * w))
            y1 = max(0, int(min_y * h))
            x2 = min(w, int(max_x * w))
            y2 = min(h, int(max_y * h))
            if x2 > x1 and y2 > y1:
                crop = frame_bgr[y1:y2, x1:x2]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
                if int(gray.max()) - int(gray.min()) > 2:
                    raw_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    crop_height, crop_width = gray.shape[:2]
                    scale = SHARPNESS_REFERENCE_SIZE / max(crop_height, crop_width)
                    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                    normalized_size = (
                        max(1, round(crop_width * scale)),
                        max(1, round(crop_height * scale)),
                    )
                    normalized_gray = cv2.resize(
                        gray,
                        normalized_size,
                        interpolation=interpolation,
                    )
                    sharpness = float(
                        cv2.Laplacian(normalized_gray, cv2.CV_64F).var()
                    )
                    if sharpness < min_sharpness:
                        return FaceQuality(
                            min(0.40, base_score * 0.5),
                            False,
                            "face_low_sharpness",
                            (min_x, min_y, width, height),
                            sharpness=sharpness,
                            raw_sharpness=raw_sharpness,
                        )
        except Exception:
            pass

    return FaceQuality(
        base_score,
        True,
        "ok",
        (min_x, min_y, width, height),
        sharpness=sharpness,
        raw_sharpness=raw_sharpness,
    )
