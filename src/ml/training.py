"""Reproducible training and evaluation for the real Mendeley data."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.feature_contract import (
    FEATURE_NAMES,
    MODEL_FEATURE_NAMES,
    TARGET_COLUMN,
    adapt_mendeley_features,
)
from src.ml.calibrate import calibrate_thresholds

LABEL_NAMES = {0: "Attentive", 1: "Inattentive"}
def _package_versions() -> dict[str, str]:
    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
        "mediapipe",
        "opencv-python-headless",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not-installed-at-training-time"
    return versions


def _pipeline(model: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", model),
        ]
    )


def _metrics(y_true: pd.Series, y_pred: Any, probabilities: Any) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve(y_true, probabilities[:, 1])
    precision, recall, _ = precision_recall_curve(y_true, probabilities[:, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": float(auc(fpr, tpr)),
        "pr_auc": float(auc(recall, precision)),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "brier_score_inattentive": float(brier_score_loss(y_true, probabilities[:, 1])),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
    }


def stratified_train_validation_test_split(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Create reproducible 70/15/15 row-wise partitions for public processed data."""
    holdout_fraction = 0.30
    test_fraction_of_holdout = 0.5
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        target,
        test_size=holdout_fraction,
        stratify=target,
        random_state=random_state,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=test_fraction_of_holdout,
        stratify=y_holdout,
        random_state=random_state + 1,
    )
    return x_train, y_train, x_validation, y_validation, x_test, y_test


def train_and_save(
    input_path: str | Path,
    *,
    model_path: str | Path = "models/attentiveness_pipeline.joblib",
    metadata_path: str | Path = "models/model_metadata.json",
    metrics_path: str | Path = "reports/metrics/internal_metrics.json",
    random_state: int = 42,
) -> dict[str, Any]:
    """Select on validation data and report final metrics on the untouched test split."""

    raw_input = pd.read_csv(input_path)
    raw_rows = int(len(raw_input))
    duplicate_rows_removed = int(raw_input.duplicated().sum())
    raw = raw_input.drop_duplicates().reset_index(drop=True)
    features = adapt_mendeley_features(raw).loc[:, MODEL_FEATURE_NAMES]
    target = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"Training input contains missing or non-numeric {TARGET_COLUMN} values")
    target = target.astype(int)
    if not set(target.unique()).issubset(set(LABEL_NAMES)):
        raise ValueError(f"Unexpected target values: {sorted(target.unique())}")
    if not MODEL_FEATURE_NAMES:
        raise ValueError("The model feature schema must not be empty")

    (
        x_train,
        y_train,
        x_validation,
        y_validation,
        x_test,
        y_test,
    ) = stratified_train_validation_test_split(
        features, target, random_state=random_state
    )
    candidates = {
        "logistic_regression": _pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state)
        ),
        "random_forest": _pipeline(
            RandomForestClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_leaf=2,
                min_samples_split=4,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "hist_gradient_boosting": _pipeline(
            HistGradientBoostingClassifier(
                max_iter=300,
                max_depth=8,
                learning_rate=0.06,
                random_state=random_state,
            )
        ),
    }

    evaluations: dict[str, Any] = {}
    fitted: dict[str, Pipeline] = {}
    for name, pipeline in candidates.items():
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_validation)
        probability = pipeline.predict_proba(x_validation)
        evaluations[name] = _metrics(y_validation, prediction, probability)
        fitted[name] = pipeline

    best_name = max(
        evaluations,
        key=lambda name: (evaluations[name]["macro_f1"], evaluations[name]["balanced_accuracy"]),
    )
    model_file = Path(model_path)
    metadata_file = Path(metadata_path)
    metrics_file = Path(metrics_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)

    selected_pipeline = fitted[best_name]
    validation_probabilities = selected_pipeline.predict_proba(x_validation)
    classes = list(selected_pipeline.classes_)
    attentive_probability = validation_probabilities[:, classes.index(0)]
    calibration_records = pd.DataFrame(
        {
            "attentive_probability": attentive_probability,
            "quality_score": 1.0,
            "label": y_validation.to_numpy(),
        }
    )
    calibration = calibrate_thresholds(
        calibration_records,
        quality_grid=(0.0,),
    ).as_dict()
    confidence_threshold = float(calibration["confidence_threshold"])

    test_probabilities = selected_pipeline.predict_proba(x_test)
    test_attentive_probability = test_probabilities[:, classes.index(0)]
    test_confidence = pd.Series(
        [
            max(float(probability), 1.0 - float(probability))
            for probability in test_attentive_probability
        ],
        index=y_test.index,
    )
    accepted = test_confidence >= confidence_threshold
    accepted_y = y_test.loc[accepted]
    accepted_probabilities = test_probabilities[accepted.to_numpy()]
    accepted_predictions = (test_attentive_probability[accepted.to_numpy()] < 0.5).astype(
        int
    )
    if accepted_y.empty or accepted_y.nunique() < 2:
        raise ValueError(
            "The validation-calibrated confidence threshold did not retain both classes "
            "in the untouched test split"
        )
    test_metrics = {
        "all_rows": _metrics(
            y_test,
            (test_attentive_probability < 0.5).astype(int),
            test_probabilities,
        ),
        "accepted_metrics": _metrics(
            accepted_y,
            accepted_predictions,
            accepted_probabilities,
        ),
        "confidence_threshold": confidence_threshold,
        "accepted_rows": int(accepted.sum()),
        "total_rows": int(len(y_test)),
        "coverage": float(accepted.mean()),
    }

    sample_probabilities = selected_pipeline.predict_proba(features.iloc[:1])
    if sample_probabilities.shape[1] != 2:
        raise ValueError("Selected model did not produce two class probabilities")

    def atomic_json_write(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary.replace(path)

    temporary_model = model_file.with_name(f".{model_file.name}.tmp")
    # Keep the previous artifact untouched until the new fitted model has been
    # validated and its temporary serialization succeeds.
    joblib.dump(selected_pipeline, temporary_model)

    metadata = {
        "trained_on": date.today().isoformat(),
        "training_date": date.today().isoformat(),
        "source_file": Path(input_path).name,
        "source_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        "source_dataset": "Mendeley Students Attention Detection Dataset V3",
        "target_column": TARGET_COLUMN,
        "target_mapping": {str(key): value for key, value in LABEL_NAMES.items()},
        "feature_names": list(MODEL_FEATURE_NAMES),
        "feature_count": len(MODEL_FEATURE_NAMES),
        "runtime_feature_names": list(FEATURE_NAMES),
        "selected_model": best_name,
        "library_versions": _package_versions(),
        "raw_rows": raw_rows,
        "duplicate_rows_removed_before_split": duplicate_rows_removed,
        "usable_rows": int(len(features)),
        "raw_class_distribution": {
            str(key): int(value)
            for key, value in raw_input[TARGET_COLUMN].value_counts().sort_index().items()
        },
        "class_distribution": {
            str(key): int(value) for key, value in target.value_counts().sort_index().items()
        },
        "split": {
            "type": "stratified_random_train_validation_test",
            "train_fraction": 0.70,
            "validation_fraction": 0.15,
            "test_fraction": 0.15,
            "random_state": random_state,
            "validation_random_state": random_state + 1,
            "group_metadata_available": False,
            "train_rows": int(len(x_train)),
            "validation_rows": int(len(x_validation)),
            "test_rows": int(len(x_test)),
        },
        "confidence_calibration": {
            **calibration,
            "calibrated_on": "validation_split",
            "quality_threshold_calibrated": False,
            "minimum_validation_coverage": 0.80,
        },
        "limitations": [
            "The public CSV has no participant/session identifiers, so grouped evaluation "
            "is unavailable.",
            "Metrics are internal processed-feature metrics, not classroom-video "
            "generalization metrics.",
            "The classifier uses only face presence/count and eye-centered nose, mouth, "
            "and iris geometry. Pose, screen-gaze, hand, interaction, phone, and face-box "
            "signals are excluded because source/runtime parity is unverified.",
            "Landmark normalization is shared by the public-data and runtime adapters, but "
            "detector-level differences and camera-domain generalization remain unvalidated.",
            "The runtime face-quality threshold is not calibrated from the processed CSV.",
        ],
    }
    metrics = {
        "metadata": metadata,
        "candidates": evaluations,
        "selected_model": best_name,
        "validation": evaluations[best_name],
        "test": test_metrics,
        "confidence_calibration": metadata["confidence_calibration"],
    }
    atomic_json_write(metadata_file, metadata)
    atomic_json_write(metrics_file, metrics)
    temporary_model.replace(model_file)
    return metrics
