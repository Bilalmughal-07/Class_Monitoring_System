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

from src.data.feature_contract import FEATURE_NAMES, TARGET_COLUMN, adapt_mendeley_features

LABEL_NAMES = {0: "Attentive", 1: "Inattentive"}
HEAD_POSE_EXTRACTION_NOTE = (
    "Mendeley head-pose columns are dataset-provided features. Runtime head pose is calculated "
    "using the project's OpenCV solvePnP implementation. Degree units and feature ordering are "
    "aligned, but exact numerical parity must be validated on local data."
)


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


def train_and_save(
    input_path: str | Path,
    *,
    model_path: str | Path = "models/attentiveness_pipeline.joblib",
    metadata_path: str | Path = "models/model_metadata.json",
    metrics_path: str | Path = "reports/metrics/internal_metrics.json",
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate models and save the best real-data pipeline."""

    raw_input = pd.read_csv(input_path)
    raw_rows = int(len(raw_input))
    duplicate_rows_removed = int(raw_input.duplicated().sum())
    raw = raw_input.drop_duplicates().reset_index(drop=True)
    features = adapt_mendeley_features(raw)
    target = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")
    if target.isna().any():
        raise ValueError(f"Training input contains missing or non-numeric {TARGET_COLUMN} values")
    target = target.astype(int)
    if not set(target.unique()).issubset(set(LABEL_NAMES)):
        raise ValueError(f"Unexpected target values: {sorted(target.unique())}")
    if len(FEATURE_NAMES) != 29:
        raise ValueError(f"Option A model requires 29 features, received {len(FEATURE_NAMES)}")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=random_state,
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
        prediction = pipeline.predict(x_test)
        probability = pipeline.predict_proba(x_test)
        evaluations[name] = _metrics(y_test, prediction, probability)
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
        "feature_names": list(FEATURE_NAMES),
        "feature_count": len(FEATURE_NAMES),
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
            "type": "stratified_random_holdout",
            "test_size": 0.2,
            "random_state": random_state,
            "group_metadata_available": False,
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
        },
        "head_pose_extraction_note": HEAD_POSE_EXTRACTION_NOTE,
        "limitations": [
            "The public CSV has no participant/session identifiers, so grouped evaluation "
            "is unavailable.",
            "Metrics are internal processed-feature metrics, not classroom-video "
            "generalization metrics.",
            "The feature contract aligns face geometry, pose angles, iris pupils, screen gaze, "
            "hand presence/interaction, and phone cues across Mendeley and MediaPipe; raw pixel "
            "frame locations and categorical labels remain excluded.",
            HEAD_POSE_EXTRACTION_NOTE,
        ],
    }
    metrics = {
        "metadata": metadata,
        "candidates": evaluations,
        "selected_model": best_name,
    }
    atomic_json_write(metadata_file, metadata)
    atomic_json_write(metrics_file, metrics)
    temporary_model.replace(model_file)
    return metrics
