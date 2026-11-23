import pandas as pd
import pytest

from src.data.feature_contract import (
    FEATURE_NAMES,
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
            }
        ]
    )


def test_mendeley_adapter_has_exact_contract_order():
    adapted = adapt_mendeley_features(sample_mendeley_frame())
    assert tuple(adapted.columns) == FEATURE_NAMES
    assert adapted.loc[0, "left_eye_x_rel"] == 0.3
    assert adapted.loc[0, "right_eye_x_rel"] == 0.7
    assert len(adapted.columns) == 16
    assert adapted.loc[0, "head_pitch"] == pytest.approx(2.5, abs=0.01)
    assert adapted.loc[0, "head_yaw"] == pytest.approx(-4.0, abs=0.01)
    assert adapted.loc[0, "head_roll"] == pytest.approx(1.25, abs=0.01)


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
    assert [features[name] for name in FEATURE_NAMES[-3:]] == [1.0, -2.0, 3.0]

    missing_pose = adapt_runtime_landmarks(landmarks, face_count=1)
    assert all(pd.isna(missing_pose[name]) for name in FEATURE_NAMES[-3:])


def test_prediction_dataframe_accepts_frozen_contract():
    landmarks = [{"x": index / 400, "y": index / 500, "z": 0.0} for index in range(300)]
    features = adapt_runtime_landmarks(landmarks, face_count=1)
    prediction_frame = pd.DataFrame([features], columns=FEATURE_NAMES)
    assert_feature_contract(prediction_frame)
