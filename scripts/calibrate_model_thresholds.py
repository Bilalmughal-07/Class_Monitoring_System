"""Calibrate model confidence on the shared validation split, not the test split."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

from src.data.feature_contract import MODEL_FEATURE_NAMES, TARGET_COLUMN, adapt_mendeley_features
from src.ml.calibrate import calibrate_thresholds
from src.ml.training import stratified_train_validation_test_split


def calibrate_and_save(
    data_path: str | Path = "data/external/attention_detection_dataset_v3.csv",
    model_path: str | Path = "models/attentiveness_pipeline.joblib",
    output_path: str | Path = "config/calibration.json",
) -> dict:
    raw = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    features = adapt_mendeley_features(raw).loc[:, MODEL_FEATURE_NAMES]
    target = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"Calibration input contains invalid {TARGET_COLUMN} values")
    target = target.astype(int)
    _x_train, _y_train, x_validation, y_validation, _x_test, _y_test = (
        stratified_train_validation_test_split(features, target, random_state=42)
    )

    pipeline = joblib.load(model_path)
    model_features = tuple(str(name) for name in getattr(pipeline, "feature_names_in_", ()))
    if model_features != MODEL_FEATURE_NAMES:
        raise ValueError(
            "Saved model feature schema does not match the public-data model schema. "
            "Retrain the model before calibration."
        )
    probabilities = pipeline.predict_proba(x_validation)
    classes = list(pipeline.classes_)
    records = pd.DataFrame(
        {
            "attentive_probability": probabilities[:, classes.index(0)],
            "quality_score": 1.0,
            "label": y_validation.to_numpy(),
        }
    )
    result = calibrate_thresholds(records, quality_grid=(0.0,)).as_dict()
    confidence = records["attentive_probability"].map(lambda value: max(value, 1 - value))
    predicted_label = (records["attentive_probability"] < 0.5).astype(int)
    accepted = confidence >= result["confidence_threshold"]
    manifest = {
        "calibrated_on": date.today().isoformat(),
        "method": "validation_confidence_only",
        "validation_samples": int(len(records)),
        "recommended_confidence_threshold": result["confidence_threshold"],
        "accuracy": float(
            accuracy_score(records.loc[accepted, "label"], predicted_label.loc[accepted])
        ),
        "macro_f1": result["macro_f1"],
        "balanced_accuracy": result["balanced_accuracy"],
        "coverage": result["coverage"],
        "accepted_count": result["accepted_count"],
        "total_count": result["total_count"],
        "quality_threshold_calibrated": False,
        "minimum_validation_coverage": 0.80,
        "runtime_quality_gate_note": (
            "The runtime face-quality threshold is configured separately and is not "
            "calibrated from processed public rows."
        ),
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Calibration written to {out_file}")
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    calibrate_and_save()
