from pathlib import Path

import pandas as pd

from src.data.feature_contract import FEATURE_NAMES
from src.ml.training import train_and_save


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
    assert result["selected_model"] in {"logistic_regression", "random_forest"}
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metadata.json").exists()
    assert set(result["candidates"]) == {"logistic_regression", "random_forest"}
    assert "metadata" in result
    assert result["metadata"]["feature_names"] == list(FEATURE_NAMES)
    assert result["metadata"]["feature_count"] == 16
    assert result["metadata"]["usable_rows"] == len(rows)
    split = result["metadata"]["split"]
    assert split["train_rows"] + split["test_rows"] == len(rows)
