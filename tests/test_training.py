from pathlib import Path

import joblib
import pandas as pd

from src.data.feature_contract import FEATURE_NAMES, MODEL_FEATURE_NAMES
from src.ml.training import stratified_train_validation_test_split, train_and_save


def test_training_saves_reloadable_artifacts(tmp_path: Path):
    rows = []
    for label in [0, 1]:
        for offset in range(8):
            rows.append(
                {
                    "face_present": 1,
                    "no_of_face": 1,
                    "face_x": 0,
                    "face_y": 0,
                    "face_w": 100,
                    "face_h": 100,
                    "left_eye_x": 25 + offset,
                    "left_eye_y": 30,
                    "right_eye_x": 75 + offset,
                    "right_eye_y": 30,
                    "nose_tip_x": 50 + offset,
                    "nose_tip_y": 50 + label * 10,
                    "mouth_x": 50 + offset,
                    "mouth_y": 70 + label * 10,
                    "head_pitch": 2.0 + label,
                    "head_yaw": -3.0 + offset * 0.1,
                    "head_roll": 1.0,
                    "pupil_left_x": 25 + offset,
                    "pupil_left_y": 30,
                    "pupil_right_x": 75 + offset,
                    "pupil_right_y": 30,
                    "gaze_on_screen": 1 - label,
                    "hand_count": label,
                    "left_hand_x": 0.3 if label else 0.0,
                    "left_hand_y": 0.7 if label else 0.0,
                    "right_hand_x": 0.0,
                    "right_hand_y": 0.0,
                    "hand_obj_interaction": label,
                    "phone_present": label,
                    "phone_conf": 0.85 if label else 0.0,
                    "label": label,
                }
            )
    source = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    result = train_and_save(
        source,
        model_path=tmp_path / "model.joblib",
        metadata_path=tmp_path / "metadata.json",
        metrics_path=tmp_path / "metrics.json",
    )
    expected_models = {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert result["selected_model"] in expected_models
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metadata.json").exists()
    assert set(result["candidates"]) == expected_models
    assert "metadata" in result
    assert result["metadata"]["feature_names"] == list(MODEL_FEATURE_NAMES)
    assert result["metadata"]["runtime_feature_names"] == list(FEATURE_NAMES)
    assert result["metadata"]["feature_count"] == len(MODEL_FEATURE_NAMES)
    assert result["metadata"]["usable_rows"] == len(rows)
    split = result["metadata"]["split"]
    assert (
        split["train_rows"] + split["validation_rows"] + split["test_rows"] == len(rows)
    )
    assert result["validation"] == result["candidates"][result["selected_model"]]
    assert result["test"]["total_rows"] == split["test_rows"]
    assert result["test"]["confidence_threshold"] == result["confidence_calibration"][
        "confidence_threshold"
    ]
    assert result["test"]["accepted_metrics"]["macro_f1"] >= 0
    assert result["test"]["all_rows"]["macro_f1"] >= 0
    assert tuple(joblib.load(tmp_path / "model.joblib").feature_names_in_) == MODEL_FEATURE_NAMES


def test_train_validation_test_split_is_deterministic_and_disjoint():
    features = pd.DataFrame({"value": range(40)})
    target = pd.Series([index % 2 for index in range(40)])
    split = stratified_train_validation_test_split(features, target, random_state=17)
    repeated = stratified_train_validation_test_split(features, target, random_state=17)

    x_train, _, x_validation, _, x_test, _ = split
    assert set(x_train.index).isdisjoint(x_validation.index)
    assert set(x_train.index).isdisjoint(x_test.index)
    assert set(x_validation.index).isdisjoint(x_test.index)
    assert [part.index.tolist() for part in (x_train, x_validation, x_test)] == [
        part.index.tolist() for part in (repeated[0], repeated[2], repeated[4])
    ]
