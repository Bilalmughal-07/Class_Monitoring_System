"""Frozen 16-feature training/inference contract.

The public Mendeley file contains features from several computer-vision modules.
Model A retains the face presence/count, normalized facial geometry, and the
three dataset-provided head-pose angles that the runtime reproduces with the
project's OpenCV ``solvePnP`` implementation.  Width/height/area features are
intentionally excluded because the Mendeley frame resolution is not confirmed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import hypot
from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "label"
MENDELEY_REQUIRED_COLUMNS = (
    "face_present",
    "no_of_face",
    "face_x",
    "face_y",
    "face_w",
    "face_h",
    "left_eye_x",
    "left_eye_y",
    "right_eye_x",
    "right_eye_y",
    "nose_tip_x",
    "nose_tip_y",
    "mouth_x",
    "mouth_y",
    "head_pitch",
    "head_yaw",
    "head_roll",
)

# Backward-compatible alias for code that used the original misspelling.
MENDEDLEY_REQUIRED_COLUMNS = MENDELEY_REQUIRED_COLUMNS

FEATURE_NAMES = (
    "face_present",
    "no_of_face",
    "left_eye_x_rel",
    "left_eye_y_rel",
    "right_eye_x_rel",
    "right_eye_y_rel",
    "nose_tip_x_rel",
    "nose_tip_y_rel",
    "mouth_x_rel",
    "mouth_y_rel",
    "eye_distance_rel",
    "nose_mouth_distance_rel",
    "face_aspect_ratio",
    "head_pitch",
    "head_yaw",
    "head_roll",
)

LANDMARK_INDEX = {
    "left_eye": 33,
    "right_eye": 263,
    "nose_tip": 1,
    "mouth": 13,
}


def _validate_mendeley_columns(frame: pd.DataFrame) -> None:
    missing = sorted(set(MENDELEY_REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Mendeley input is missing required columns: {missing}")


def _relative_coordinates(frame: pd.DataFrame, x: str, y: str) -> tuple[pd.Series, pd.Series]:
    width = frame["face_w"].replace(0, np.nan)
    height = frame["face_h"].replace(0, np.nan)
    valid = frame["face_present"].eq(1) & width.notna() & height.notna()
    x_rel = ((frame[x] - frame["face_x"]) / width).where(valid)
    y_rel = ((frame[y] - frame["face_y"]) / height).where(valid)
    return x_rel, y_rel


def adapt_mendeley_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert audited Mendeley columns into the exact runtime feature schema."""

    _validate_mendeley_columns(frame)
    numeric = frame.copy()
    for column in MENDELEY_REQUIRED_COLUMNS:
        # Invalid and missing pose values remain NaN for the pipeline imputer;
        # they are never silently converted to a meaningful-looking zero.
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    result = pd.DataFrame(index=frame.index)
    result["face_present"] = numeric["face_present"]
    result["no_of_face"] = numeric["no_of_face"]

    for name in ("left_eye", "right_eye", "nose_tip", "mouth"):
        result[f"{name}_x_rel"], result[f"{name}_y_rel"] = _relative_coordinates(
            numeric, f"{name}_x", f"{name}_y"
        )

    left_x = result["left_eye_x_rel"]
    left_y = result["left_eye_y_rel"]
    right_x = result["right_eye_x_rel"]
    right_y = result["right_eye_y_rel"]
    result["eye_distance_rel"] = np.hypot(right_x - left_x, right_y - left_y)
    result["nose_mouth_distance_rel"] = np.hypot(
        result["mouth_x_rel"] - result["nose_tip_x_rel"],
        result["mouth_y_rel"] - result["nose_tip_y_rel"],
    )
    result["face_aspect_ratio"] = (
        numeric["face_w"] / numeric["face_h"].replace(0, np.nan)
    ).where(numeric["face_present"].eq(1))
    result["head_pitch"] = np.degrees(numeric["head_pitch"])
    result["head_yaw"] = np.degrees(numeric["head_yaw"])
    result["head_roll"] = np.degrees(numeric["head_roll"])
    adapted = result.loc[:, FEATURE_NAMES]
    assert_feature_contract(adapted)
    return adapted


def adapt_runtime_landmarks(
    landmarks: Sequence[Mapping[str, float] | Any],
    *,
    face_count: int,
    head_pose: Mapping[str, float] | Any | None = None,
) -> dict[str, float]:
    """Convert normalized MediaPipe landmarks into the same feature schema.

    Coordinates use MediaPipe's unmirrored image convention: x increases from
    the left edge of the decoded frame and y increases downward. The caller
    supplies one face's landmarks and the total number of faces in that frame.
    """

    if face_count < 1:
        raise ValueError("face_count must be at least 1 for a runtime face record")

    def coord(index: int, axis: str) -> float:
        point = landmarks[index]
        if isinstance(point, Mapping):
            return float(point[axis])
        return float(getattr(point, axis))

    points = {
        name: (coord(index, "x"), coord(index, "y"))
        for name, index in LANDMARK_INDEX.items()
    }
    all_x = [
        float(point["x"] if isinstance(point, Mapping) else getattr(point, "x"))
        for point in landmarks
    ]
    all_y = [
        float(point["y"] if isinstance(point, Mapping) else getattr(point, "y"))
        for point in landmarks
    ]
    xs = all_x or [point[0] for point in points.values()]
    ys = all_y or [point[1] for point in points.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    # Use the full landmark extent as a stable bbox proxy, matching the
    # normalized geometry derived from the source face bounding box.
    width = max(max_x - min_x, np.finfo(float).eps)
    height = max(max_y - min_y, np.finfo(float).eps)

    def rel(point: tuple[float, float]) -> tuple[float, float]:
        return (point[0] - min_x) / width, (point[1] - min_y) / height

    rel_points = {name: rel(point) for name, point in points.items()}
    left_eye = rel_points["left_eye"]
    right_eye = rel_points["right_eye"]
    nose = rel_points["nose_tip"]
    mouth = rel_points["mouth"]

    def pose_value(name: str) -> float:
        if head_pose is None:
            return float("nan")
        value = (
            head_pose.get(name)
            if isinstance(head_pose, Mapping)
            else getattr(head_pose, name, None)
        )
        try:
            return float(value) if value is not None else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    features = {
        "face_present": 1.0,
        "no_of_face": float(face_count),
        "left_eye_x_rel": left_eye[0],
        "left_eye_y_rel": left_eye[1],
        "right_eye_x_rel": right_eye[0],
        "right_eye_y_rel": right_eye[1],
        "nose_tip_x_rel": nose[0],
        "nose_tip_y_rel": nose[1],
        "mouth_x_rel": mouth[0],
        "mouth_y_rel": mouth[1],
        "eye_distance_rel": hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]),
        "nose_mouth_distance_rel": hypot(mouth[0] - nose[0], mouth[1] - nose[1]),
        "face_aspect_ratio": width / height,
        "head_pitch": pose_value("pitch"),
        "head_yaw": pose_value("yaw"),
        "head_roll": pose_value("roll"),
    }
    if tuple(features) != FEATURE_NAMES:
        raise ValueError("Runtime extractor returned a feature schema mismatch")
    return features


def assert_feature_contract(frame: pd.DataFrame) -> None:
    """Raise a clear error unless columns and order match the frozen contract."""

    actual = tuple(frame.columns)
    if actual != FEATURE_NAMES:
        raise ValueError(f"Feature schema mismatch. Expected {FEATURE_NAMES}, received {actual}")
