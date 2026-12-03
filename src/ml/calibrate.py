"""Validation-only confidence/quality threshold calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Iterable

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


@dataclass(frozen=True)
class CalibrationResult:
    confidence_threshold: float
    min_quality_score: float
    macro_f1: float
    balanced_accuracy: float
    coverage: float
    accepted_count: int
    total_count: int

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def calibrate_thresholds(
    records: pd.DataFrame,
    *,
    confidence_grid: Iterable[float] = (
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
    ),
    quality_grid: Iterable[float] = (0.0, 0.25, 0.50, 0.60, 0.70),
    minimum_coverage: float = 0.80,
) -> CalibrationResult:
    """Choose rejection thresholds using validation labels only.

    `label` must be 0 for Attentive and 1 for Inattentive. Rejected rows are
    excluded from classification metrics and reported through coverage. By default,
    selection maximizes macro-F1 subject to at least 80% validation coverage.
    """

    required = {"attentive_probability", "quality_score", "label"}
    missing = sorted(required - set(records.columns))
    if missing:
        raise ValueError(f"Calibration records are missing columns: {missing}")
    if records.empty:
        raise ValueError("Cannot calibrate thresholds on an empty validation set")
    if not 0 <= minimum_coverage <= 1:
        raise ValueError("minimum_coverage must be between 0 and 1")

    frame = records.dropna(subset=list(required)).copy()
    if frame.empty or frame["label"].nunique() < 2:
        raise ValueError("Validation set must contain both target classes")
    frame["confidence"] = frame["attentive_probability"].apply(lambda value: max(value, 1 - value))
    frame["predicted_label"] = (frame["attentive_probability"] < 0.5).astype(int)
    candidates: list[CalibrationResult] = []
    for confidence_threshold, quality_threshold in product(confidence_grid, quality_grid):
        accepted = frame[
            (frame["confidence"] >= confidence_threshold)
            & (frame["quality_score"] >= quality_threshold)
        ]
        if (
            accepted.empty
            or accepted["label"].nunique() < 2
            or len(accepted) / len(frame) < minimum_coverage
        ):
            continue
        candidates.append(
            CalibrationResult(
                confidence_threshold=float(confidence_threshold),
                min_quality_score=float(quality_threshold),
                macro_f1=float(
                    f1_score(accepted["label"], accepted["predicted_label"], average="macro")
                ),
                balanced_accuracy=float(
                    balanced_accuracy_score(accepted["label"], accepted["predicted_label"])
                ),
                coverage=float(len(accepted) / len(frame)),
                accepted_count=int(len(accepted)),
                total_count=int(len(frame)),
            )
        )
    if not candidates:
        raise ValueError("No threshold combination retained both classes")
    return max(candidates, key=lambda item: (item.macro_f1, item.balanced_accuracy, item.coverage))
