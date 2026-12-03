"""Shared 29-feature extraction contract and conservative public-data model schema."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import hypot, isfinite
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
    "pupil_left_x",
    "pupil_left_y",
    "pupil_right_x",
    "pupil_right_y",
    "gaze_on_screen",
    "hand_count",
    "left_hand_x",
    "left_hand_y",
    "right_hand_x",
    "right_hand_y",
    "hand_obj_interaction",
    "phone_present",
    "phone_conf",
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
    "pupil_left_x_rel",
    "pupil_left_y_rel",
    "pupil_right_x_rel",
    "pupil_right_y_rel",
    "gaze_on_screen",
    "hand_count",
    "left_hand_x",
    "left_hand_y",
    "right_hand_x",
    "right_hand_y",
    "hand_obj_interaction",
    "phone_present",
    "phone_conf",
)

# These features share a mathematical transform across adapters; detector-level
# and camera-domain parity are not established by this schema.
MODEL_FEATURE_NAMES = (
    "face_present",
    "no_of_face",
    "nose_tip_x_rel",
    "nose_tip_y_rel",
    "mouth_x_rel",
    "mouth_y_rel",
    "nose_mouth_distance_rel",
    "pupil_left_x_rel",
    "pupil_left_y_rel",
    "pupil_right_x_rel",
    "pupil_right_y_rel",
)

LANDMARK_INDEX = {
    "left_eye": 33,
    "right_eye": 263,
    "nose_tip": 1,
    "mouth": 13,
}

IRIS_LANDMARK_INDEX = {
    "pupil_left": 468,
    "pupil_right": 473,
}


def _validate_mendeley_columns(frame: pd.DataFrame) -> None:
    missing = sorted(set(MENDELEY_REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Mendeley input is missing required columns: {missing}")


def _eye_centered_coordinates(
    points: Mapping[str, tuple[float, float]],
) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Normalize points by inter-eye distance, with axes aligned to the eyes and nose."""
    missing = {name: (float("nan"), float("nan")) for name in points}
    anchor_names = ("left_eye", "right_eye", "nose_tip", "mouth")
    if any(
        not isfinite(value)
        for name in anchor_names
        for value in points[name]
    ):
        return missing, float("nan"), float("nan")

    left_eye = points["left_eye"]
    right_eye = points["right_eye"]
    if right_eye[0] < left_eye[0]:
        left_eye, right_eye = right_eye, left_eye
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    eye_distance = hypot(dx, dy)
    if eye_distance <= np.finfo(float).eps:
        return missing, float("nan"), float("nan")

    origin = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
    axis_x = dx / eye_distance
    axis_y = dy / eye_distance
    normal_x, normal_y = -axis_y, axis_x
    nose = points["nose_tip"]
    nose_projection = (nose[0] - origin[0]) * normal_x + (nose[1] - origin[1]) * normal_y
    if abs(nose_projection) <= np.finfo(float).eps:
        mouth = points["mouth"]
        nose_projection = (
            (mouth[0] - origin[0]) * normal_x + (mouth[1] - origin[1]) * normal_y
        )
    if nose_projection < 0:
        normal_x, normal_y = -normal_x, -normal_y

    normalized = {
        name: (
            ((point[0] - origin[0]) * axis_x + (point[1] - origin[1]) * axis_y)
            / eye_distance,
            ((point[0] - origin[0]) * normal_x + (point[1] - origin[1]) * normal_y)
            / eye_distance,
        )
        for name, point in points.items()
        if all(isfinite(value) for value in point)
    }
    normalized["left_eye"] = (-0.5, 0.0)
    normalized["right_eye"] = (0.5, 0.0)
    normalized.update(
        {name: (float("nan"), float("nan")) for name in points if name not in normalized}
    )
    nose_mouth_distance = hypot(
        points["mouth"][0] - points["nose_tip"][0],
        points["mouth"][1] - points["nose_tip"][1],
    ) / eye_distance
    return normalized, 1.0, nose_mouth_distance


def adapt_mendeley_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert Mendeley columns into the shared runtime feature schema."""

    _validate_mendeley_columns(frame)
    numeric = frame.copy()
    for column in MENDELEY_REQUIRED_COLUMNS:
        # Invalid and missing pose values remain NaN for the pipeline imputer;
        # they are never silently converted to a meaningful-looking zero.
        numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    result = pd.DataFrame(index=frame.index)
    result["face_present"] = numeric["face_present"]
    result["no_of_face"] = numeric["no_of_face"]

    relative_rows: list[dict[str, Any]] = []
    for row in numeric.itertuples(index=False):
        row_values = row._asdict()
        points = {
            name: (float(row_values[f"{name}_x"]), float(row_values[f"{name}_y"]))
            for name in ("left_eye", "right_eye", "nose_tip", "mouth")
        }
        normalized, eye_distance, nose_mouth_distance = _eye_centered_coordinates(points)
        relative_rows.append(
            {
                **{
                    f"{name}_{axis}_rel": normalized[name][index]
                    for name in ("left_eye", "right_eye", "nose_tip", "mouth")
                    for axis, index in (("x", 0), ("y", 1))
                },
                "eye_distance_rel": eye_distance,
                "nose_mouth_distance_rel": nose_mouth_distance,
            }
        )
    geometry = pd.DataFrame(relative_rows, index=frame.index)
    for column in geometry:
        result[column] = geometry[column].where(numeric["face_present"].eq(1))

    result["face_aspect_ratio"] = (
        numeric["face_w"] / numeric["face_h"].replace(0, np.nan)
    ).where(numeric["face_present"].eq(1))
    result["head_pitch"] = np.degrees(numeric["head_pitch"])
    result["head_yaw"] = np.degrees(numeric["head_yaw"])
    result["head_roll"] = np.degrees(numeric["head_roll"])

    pupil_values: list[dict[str, float]] = []
    for row in numeric.itertuples(index=False):
        row_values = row._asdict()
        points = {
            name: (float(row_values[f"{name}_x"]), float(row_values[f"{name}_y"]))
            for name in ("left_eye", "right_eye", "nose_tip", "mouth")
        }
        pupil_sources = [
            (
                float(row_values["pupil_left_x"]),
                float(row_values["pupil_left_y"]),
            ),
            (
                float(row_values["pupil_right_x"]),
                float(row_values["pupil_right_y"]),
            ),
        ]
        pupil_names = ("pupil_left", "pupil_right")
        for name, point in zip(pupil_names, pupil_sources):
            points[name] = point
        normalized, _, _ = _eye_centered_coordinates(points)
        valid_pupils = [
            normalized[name]
            for name, point in zip(pupil_names, pupil_sources)
            if point[0] > 0
            and point[1] > 0
            and all(isfinite(value) for value in normalized[name])
        ]
        pupil_row = {
            "pupil_left_x_rel": float("nan"),
            "pupil_left_y_rel": float("nan"),
            "pupil_right_x_rel": float("nan"),
            "pupil_right_y_rel": float("nan"),
        }
        if len(valid_pupils) == 2:
            valid_pupils.sort(key=lambda point: point[0])
            pupil_row.update(
                {
                    "pupil_left_x_rel": valid_pupils[0][0],
                    "pupil_left_y_rel": valid_pupils[0][1],
                    "pupil_right_x_rel": valid_pupils[1][0],
                    "pupil_right_y_rel": valid_pupils[1][1],
                }
            )
        elif valid_pupils:
            side = "left" if valid_pupils[0][0] < 0 else "right"
            pupil_row[f"pupil_{side}_x_rel"] = valid_pupils[0][0]
            pupil_row[f"pupil_{side}_y_rel"] = valid_pupils[0][1]
        pupil_values.append(pupil_row)
    pupil_frame = pd.DataFrame(pupil_values, index=frame.index)
    for column in pupil_frame:
        result[column] = pupil_frame[column].where(numeric["face_present"].eq(1))

    result["gaze_on_screen"] = numeric["gaze_on_screen"].astype(float)
    result["hand_count"] = numeric["hand_count"].astype(float)
    result["left_hand_x"] = numeric["left_hand_x"].astype(float)
    result["left_hand_y"] = numeric["left_hand_y"].astype(float)
    result["right_hand_x"] = numeric["right_hand_x"].astype(float)
    result["right_hand_y"] = numeric["right_hand_y"].astype(float)
    result["hand_obj_interaction"] = numeric["hand_obj_interaction"].astype(float)
    result["phone_present"] = numeric["phone_present"].astype(float)
    result["phone_conf"] = numeric["phone_conf"].astype(float)

    adapted = result.loc[:, FEATURE_NAMES]
    assert_feature_contract(adapted)
    return adapted


def compute_gaze_on_screen_indicator(
    *,
    has_iris_landmarks: bool,
    ear: float | None = None,
    iris_gaze: float | None = None,
    iris_gaze_v: float | None = None,
    head_yaw: float | None = None,
    head_pitch: float | None = None,
    max_abs_yaw: float = 22.0,
    min_pitch: float = -16.0,
    max_pitch: float = 24.0,
) -> float:
    """Estimate Mendeley-compatible `gaze_on_screen` binary signal from MediaPipe cues."""
    if not has_iris_landmarks:
        return float("nan")
    if ear is not None and ear < 0.15:
        return 0.0
    if iris_gaze is not None and not (0.28 <= iris_gaze <= 0.72):
        return 0.0
    if iris_gaze_v is not None and not (0.25 <= iris_gaze_v <= 0.75):
        return 0.0
    if head_yaw is not None and isfinite(head_yaw) and abs(head_yaw) > max_abs_yaw:
        return 0.0
    if head_pitch is not None and isfinite(head_pitch) and (
        head_pitch < min_pitch or head_pitch > max_pitch
    ):
        return 0.0
    return 1.0


def adapt_runtime_landmarks(
    landmarks: Sequence[Mapping[str, float] | Any],
    *,
    face_count: int,
    head_pose: Mapping[str, float] | Any | None = None,
    ear: float | None = None,
    iris_gaze: float | None = None,
    iris_gaze_v: float | None = None,
    hand_features: Mapping[str, float] | None = None,
    phone_features: Mapping[str, float] | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> dict[str, float]:
    """Convert MediaPipe landmarks into the shared 29-feature extraction schema.

    When frame dimensions are supplied, normalized image coordinates are first
    converted to pixels so horizontal and vertical units match the dataset.
    """

    if face_count < 1:
        raise ValueError("face_count must be at least 1 for a runtime face record")
    if (frame_width is None) != (frame_height is None):
        raise ValueError("frame_width and frame_height must be supplied together")
    if frame_width is not None and (frame_width <= 0 or frame_height <= 0):
        raise ValueError("frame dimensions must be positive")

    scale_x = float(frame_width) if frame_width is not None else 1.0
    scale_y = float(frame_height) if frame_height is not None else 1.0

    def coord(index: int, axis: str) -> float:
        point = landmarks[index]
        if isinstance(point, Mapping):
            value = float(point[axis])
        else:
            value = float(getattr(point, axis))
        return value * (scale_x if axis == "x" else scale_y)

    points = {
        name: (coord(index, "x"), coord(index, "y"))
        for name, index in LANDMARK_INDEX.items()
    }
    all_x = [coord(index, "x") for index in range(len(landmarks))]
    all_y = [coord(index, "y") for index in range(len(landmarks))]
    xs = all_x or [point[0] for point in points.values()]
    ys = all_y or [point[1] for point in points.values()]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    # Use the full landmark extent as a stable bbox proxy, matching the
    # normalized geometry derived from the source face bounding box.
    width = max(max_x - min_x, np.finfo(float).eps)
    height = max(max_y - min_y, np.finfo(float).eps)

    normalized_points, eye_distance, nose_mouth_distance = _eye_centered_coordinates(points)
    rel_points = {
        name: normalized_points[name]
        for name in ("left_eye", "right_eye", "nose_tip", "mouth")
    }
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

    pitch_val = pose_value("pitch")
    yaw_val = pose_value("yaw")
    roll_val = pose_value("roll")

    has_iris = len(landmarks) >= 478
    eyes_visible = has_iris and (ear is None or ear >= 0.15)
    if eyes_visible:
        pupil_points = {
            **points,
            "pupil_left": (
                coord(IRIS_LANDMARK_INDEX["pupil_left"], "x"),
                coord(IRIS_LANDMARK_INDEX["pupil_left"], "y"),
            ),
            "pupil_right": (
                coord(IRIS_LANDMARK_INDEX["pupil_right"], "x"),
                coord(IRIS_LANDMARK_INDEX["pupil_right"], "y"),
            ),
        }
        pupil_coordinates, _, _ = _eye_centered_coordinates(pupil_points)
        pupils = [
            pupil_coordinates["pupil_left"],
            pupil_coordinates["pupil_right"],
        ]
        pupils = [
            point for point in pupils if all(isfinite(value) for value in point)
        ]
        pupil_left_x_rel = pupil_left_y_rel = float("nan")
        pupil_right_x_rel = pupil_right_y_rel = float("nan")
        if len(pupils) == 2:
            pupils.sort(key=lambda point: point[0])
            pupil_left_x_rel, pupil_left_y_rel = pupils[0]
            pupil_right_x_rel, pupil_right_y_rel = pupils[1]
        elif pupils:
            side = "left" if pupils[0][0] < 0 else "right"
            if side == "left":
                pupil_left_x_rel, pupil_left_y_rel = pupils[0]
            else:
                pupil_right_x_rel, pupil_right_y_rel = pupils[0]
    else:
        pupil_left_x_rel = float("nan")
        pupil_left_y_rel = float("nan")
        pupil_right_x_rel = float("nan")
        pupil_right_y_rel = float("nan")

    gaze_on_screen = compute_gaze_on_screen_indicator(
        has_iris_landmarks=has_iris,
        ear=ear,
        iris_gaze=iris_gaze,
        iris_gaze_v=iris_gaze_v,
        head_yaw=yaw_val if isfinite(yaw_val) else None,
        head_pitch=pitch_val if isfinite(pitch_val) else None,
    )

    h_feat = hand_features or {}
    p_feat = phone_features or {}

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
        "eye_distance_rel": eye_distance,
        "nose_mouth_distance_rel": nose_mouth_distance,
        "face_aspect_ratio": width / height,
        "head_pitch": pitch_val,
        "head_yaw": yaw_val,
        "head_roll": roll_val,
        "pupil_left_x_rel": pupil_left_x_rel,
        "pupil_left_y_rel": pupil_left_y_rel,
        "pupil_right_x_rel": pupil_right_x_rel,
        "pupil_right_y_rel": pupil_right_y_rel,
        "gaze_on_screen": gaze_on_screen,
        "hand_count": float(h_feat.get("hand_count", 0.0)),
        "left_hand_x": float(h_feat.get("left_hand_x", 0.0)),
        "left_hand_y": float(h_feat.get("left_hand_y", 0.0)),
        "right_hand_x": float(h_feat.get("right_hand_x", 0.0)),
        "right_hand_y": float(h_feat.get("right_hand_y", 0.0)),
        "hand_obj_interaction": float(h_feat.get("hand_obj_interaction", 0.0)),
        "phone_present": float(p_feat.get("phone_present", 0.0)),
        "phone_conf": float(p_feat.get("phone_conf", 0.0)),
    }
    if tuple(features) != FEATURE_NAMES:
        raise ValueError("Runtime extractor returned a feature schema mismatch")
    return features


def assert_feature_contract(frame: pd.DataFrame) -> None:
    """Raise a clear error unless columns and order match the frozen contract."""

    actual = tuple(frame.columns)
    if actual != FEATURE_NAMES:
        raise ValueError(f"Feature schema mismatch. Expected {FEATURE_NAMES}, received {actual}")
