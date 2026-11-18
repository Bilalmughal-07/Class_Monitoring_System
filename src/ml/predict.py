"""Model prediction and uncertainty rejection utilities."""

from __future__ import annotations

from typing import Any


def classify_probability(
    attentive_probability: float,
    *,
    quality_score: float,
    confidence_threshold: float = 0.60,
    min_quality_score: float = 0.50,
) -> str:
    """Return an application class from a binary model probability."""

    prediction, _confidence, _reason = classify_probability_with_reason(
        attentive_probability,
        quality_score=quality_score,
        confidence_threshold=confidence_threshold,
        min_quality_score=min_quality_score,
    )
    return prediction


def classify_probability_with_reason(
    attentive_probability: float,
    *,
    quality_score: float,
    confidence_threshold: float = 0.60,
    min_quality_score: float = 0.50,
) -> tuple[str, float, str]:
    """Return a class, confidence estimate, and human-readable uncertainty reason."""

    if not 0 <= attentive_probability <= 1:
        raise ValueError("attentive_probability must be between 0 and 1")
    if not 0 <= quality_score <= 1:
        raise ValueError("quality_score must be between 0 and 1")
    if not 0.5 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between 0.5 and 1")
    if not 0 <= min_quality_score <= 1:
        raise ValueError("min_quality_score must be between 0 and 1")

    confidence = max(attentive_probability, 1 - attentive_probability)
    if quality_score < min_quality_score:
        return "Uncertain", confidence, "Face quality below minimum threshold"
    if confidence < confidence_threshold:
        return "Uncertain", confidence, "Probability below confidence threshold"
    prediction = "Attentive" if attentive_probability >= 0.5 else "Inattentive"
    return prediction, confidence, ""


def prediction_record(
    *,
    timestamp_ms: int,
    window_id: int,
    temporary_face_index: int,
    attentive_probability: float,
    quality_score: float,
    confidence_threshold: float,
    min_quality_score: float,
) -> dict[str, Any]:
    """Build the stable, anonymous prediction record schema."""

    prediction = classify_probability(
        attentive_probability,
        quality_score=quality_score,
        confidence_threshold=confidence_threshold,
        min_quality_score=min_quality_score,
    )
    return {
        "timestamp_ms": int(timestamp_ms),
        "window_id": int(window_id),
        "temporary_face_index": int(temporary_face_index),
        "attentive_probability": float(attentive_probability),
        "inattentive_probability": float(1 - attentive_probability),
        "quality_score": float(quality_score),
        "prediction": prediction,
        "accepted_for_aggregation": prediction != "Uncertain",
    }
