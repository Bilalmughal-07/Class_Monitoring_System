import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.feature_contract import (
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    adapt_mendeley_features,
    adapt_runtime_landmarks,
    assert_feature_contract,
)


def sample_mendeley_frame():
    return pd.DataFrame(
        [
            {
                "face_present": 1,
                "no_of_face": 1,
                "face_x": 10,
                "face_y": 20,
                "face_w": 100,
                "face_h": 120,
                "left_eye_x": 40,
                "left_eye_y": 50,
                "right_eye_x": 80,
                "right_eye_y": 50,
                "nose_tip_x": 60,
                "nose_tip_y": 80,
                "mouth_x": 60,
                "mouth_y": 105,
                "head_pitch": 0.04363323129985824,
                "head_yaw": -0.06981317007977318,
                "head_roll": 0.02181661564992912,
                "pupil_left_x": 40,
                "pupil_left_y": 50,
                "pupil_right_x": 80,
                "pupil_right_y": 50,
                "gaze_on_screen": 1,
                "hand_count": 1,
                "left_hand_x": 0.30,
                "left_hand_y": 0.80,
                "right_hand_x": 0.0,
                "right_hand_y": 0.0,
                "hand_obj_interaction": 0,
                "phone_present": 0,
                "phone_conf": 0.0,
            }
        ]
    )


def test_mendeley_adapter_has_exact_contract_order():
    adapted = adapt_mendeley_features(sample_mendeley_frame())
    assert tuple(adapted.columns) == FEATURE_NAMES
    assert adapted.loc[0, "left_eye_x_rel"] == pytest.approx(-0.5)
    assert adapted.loc[0, "right_eye_x_rel"] == pytest.approx(0.5)
    assert adapted.loc[0, "nose_tip_y_rel"] == pytest.approx(0.75)
    assert adapted.loc[0, "nose_mouth_distance_rel"] == pytest.approx(0.625)
    assert len(adapted.columns) == 29
    assert adapted.loc[0, "head_pitch"] == pytest.approx(2.5, abs=0.01)
    assert adapted.loc[0, "head_yaw"] == pytest.approx(-4.0, abs=0.01)
    assert adapted.loc[0, "head_roll"] == pytest.approx(1.25, abs=0.01)
    assert adapted.loc[0, "gaze_on_screen"] == 1.0
    assert adapted.loc[0, "hand_count"] == 1.0


def test_mendeley_missing_pose_values_are_nan_not_zero():
    frame = sample_mendeley_frame()
    frame.loc[0, ["head_pitch", "head_yaw", "head_roll"]] = None
    adapted = adapt_mendeley_features(frame)
    assert adapted[["head_pitch", "head_yaw", "head_roll"]].isna().all().all()


def test_mendeley_pose_values_are_coerced_to_numeric():
    frame = sample_mendeley_frame()
    frame["head_pitch"] = frame["head_pitch"].astype(object)
    frame.loc[0, "head_pitch"] = "0.043633"
    adapted = adapt_mendeley_features(frame)
    assert adapted.loc[0, "head_pitch"] == pytest.approx(2.5, abs=0.01)


def test_contract_rejects_missing_source_column():
    frame = sample_mendeley_frame().drop(columns=["mouth_y"])
    with pytest.raises(ValueError, match="missing required columns"):
        adapt_mendeley_features(frame)


def test_contract_order_is_checked():
    frame = pd.DataFrame(columns=list(reversed(FEATURE_NAMES)))
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        assert_feature_contract(frame)


def test_runtime_adapter_has_same_feature_names():
    landmarks = [{"x": index / 10, "y": index / 20, "z": 0.0} for index in range(300)]
    features = adapt_runtime_landmarks(landmarks, face_count=1)
    assert tuple(features) == FEATURE_NAMES
    assert features["face_present"] == 1.0


def test_runtime_adapter_preserves_pose_order_and_missing_values():
    landmarks = [{"x": index / 400, "y": index / 500, "z": 0.0} for index in range(300)]
    features = adapt_runtime_landmarks(
        landmarks,
        face_count=1,
        head_pose={"pitch": 1.0, "yaw": -2.0, "roll": 3.0},
    )
    assert tuple(features) == FEATURE_NAMES
    pose_cols = ("head_pitch", "head_yaw", "head_roll")
    assert [features[name] for name in pose_cols] == [1.0, -2.0, 3.0]

    missing_pose = adapt_runtime_landmarks(landmarks, face_count=1)
    assert all(pd.isna(missing_pose[name]) for name in pose_cols)


def test_mendeley_zero_pupils_become_nan_and_runtime_478_populates_iris():
    frame = sample_mendeley_frame()
    frame.loc[0, ["pupil_left_x", "pupil_left_y"]] = 0.0
    adapted = adapt_mendeley_features(frame)
    assert pd.isna(adapted.loc[0, "pupil_left_x_rel"])
    assert pd.isna(adapted.loc[0, "pupil_left_y_rel"])
    assert adapted.loc[0, "pupil_right_x_rel"] == pytest.approx(0.5, abs=0.01)

    landmarks = [
        {"x": 0.1 + (index % 20) * 0.02, "y": 0.1 + (index % 20) * 0.02}
        for index in range(478)
    ]
    landmarks[468] = {"x": 0.22, "y": 0.25}
    landmarks[473] = {"x": 0.38, "y": 0.25}
    features = adapt_runtime_landmarks(
        landmarks,
        face_count=1,
        head_pose={"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        ear=0.28,
        iris_gaze=0.50,
        iris_gaze_v=0.50,
        hand_features={
            "hand_count": 1.0,
            "left_hand_x": 0.32,
            "left_hand_y": 0.78,
            "hand_obj_interaction": 1.0,
        },
        phone_features={"phone_present": 1.0, "phone_conf": 0.84},
    )
    assert features["gaze_on_screen"] == 1.0
    assert features["phone_present"] == 1.0
    assert features["phone_conf"] == pytest.approx(0.84)
    assert features["hand_obj_interaction"] == 1.0
    assert pd.notna(features["pupil_left_x_rel"])


def test_prediction_dataframe_accepts_frozen_contract():
    landmarks = [{"x": index / 400, "y": index / 500, "z": 0.0} for index in range(300)]
    features = adapt_runtime_landmarks(landmarks, face_count=1)
    prediction_frame = pd.DataFrame([features], columns=FEATURE_NAMES)
    assert_feature_contract(prediction_frame)


def test_training_and_runtime_geometry_share_the_same_coordinate_transform():
    source = adapt_mendeley_features(sample_mendeley_frame())
    landmarks = [{"x": 0.3, "y": 0.4, "z": 0.0} for _ in range(478)]
    landmarks[33] = {"x": 0.2, "y": 50 / 240, "z": 0.0}
    landmarks[263] = {"x": 0.4, "y": 50 / 240, "z": 0.0}
    landmarks[1] = {"x": 0.3, "y": 80 / 240, "z": 0.0}
    landmarks[13] = {"x": 0.3, "y": 105 / 240, "z": 0.0}
    landmarks[468] = {"x": 0.2, "y": 50 / 240, "z": 0.0}
    landmarks[473] = {"x": 0.4, "y": 50 / 240, "z": 0.0}
    runtime = adapt_runtime_landmarks(
        landmarks,
        face_count=1,
        frame_width=200,
        frame_height=240,
    )

    for name in MODEL_FEATURE_NAMES:
        assert runtime[name] == pytest.approx(source.loc[0, name])


def test_published_feature_manifest_matches_code_schemas():
    manifest_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "manifests"
        / "feature_contract.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["runtime_feature_count"] == len(FEATURE_NAMES)
    assert manifest["classifier_feature_count"] == len(MODEL_FEATURE_NAMES)
    assert tuple(manifest["classifier_features"]) == MODEL_FEATURE_NAMES
    assert tuple(
        feature["name"]
        for feature in manifest["features"]
        if feature["classifier_input"]
    ) == MODEL_FEATURE_NAMES
