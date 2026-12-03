"""Frozen 29-feature multi-modal training/inference contract (Option A).

Retains the original 16 face geometry and head-pose features, plus 13 runtime-
compatible MediaPipe multi-modal signals:
- Face-relative iris/pupil coordinates (landmarks 468, 473)
- Screen-centered gaze indicator (`gaze_on_screen`)
- MediaPipe HandLandmarker normalized hand counts, locations, and interaction
- MediaPipe ObjectDetector cell-phone presence and confidence
"""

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

    pupil_left_valid = (numeric["pupil_left_x"] > 0) & (numeric["pupil_left_y"] > 0)
    pupil_right_valid = (numeric["pupil_right_x"] > 0) & (numeric["pupil_right_y"] > 0)
    plx_rel, ply_rel = _relative_coordinates(numeric, "pupil_left_x", "pupil_left_y")
    prx_rel, pry_rel = _relative_coordinates(numeric, "pupil_right_x", "pupil_right_y")
    result["pupil_left_x_rel"] = plx_rel.where(pupil_left_valid)
    result["pupil_left_y_rel"] = ply_rel.where(pupil_left_valid)
    result["pupil_right_x_rel"] = prx_rel.where(pupil_right_valid)
    result["pupil_right_y_rel"] = pry_rel.where(pupil_right_valid)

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
) -> dict[str, float]:
    """Convert normalized MediaPipe landmarks into the same 29-feature schema.

    Coordinates use MediaPipe's unmirrored image convention: x increases from
    the left edge of the decoded frame and y increases downward. The caller
    supplies one face's landmarks, total face count, and optional hand/phone context.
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

    pitch_val = pose_value("pitch")
    yaw_val = pose_value("yaw")
    roll_val = pose_value("roll")

    has_iris = len(landmarks) >= 478
    eyes_visible = has_iris and (ear is None or ear >= 0.15)
    if eyes_visible:
        pl = rel((coord(IRIS_LANDMARK_INDEX["pupil_left"], "x"),
                  coord(IRIS_LANDMARK_INDEX["pupil_left"], "y")))
        pr = rel((coord(IRIS_LANDMARK_INDEX["pupil_right"], "x"),
                  coord(IRIS_LANDMARK_INDEX["pupil_right"], "y")))
        pupil_left_x_rel, pupil_left_y_rel = pl
        pupil_right_x_rel, pupil_right_y_rel = pr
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
        "eye_distance_rel": hypot(right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]),
        "nose_mouth_distance_rel": hypot(mouth[0] - nose[0], mouth[1] - nose[1]),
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
