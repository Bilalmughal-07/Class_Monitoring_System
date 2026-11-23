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
    ear: float | None = None,
    head_yaw: float | None = None,
    head_pitch: float | None = None,
    iris_gaze: float | None = None,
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

    # 1. Face quality gate
    if quality_score < min_quality_score:
        confidence = max(attentive_probability, 1 - attentive_probability)
        return "Uncertain", confidence, "Face quality below minimum threshold"

    # 2. Behavioral gates (high-confidence observable behavioral overrides)
    # Check for closed eyes / sleeping (EAR < 0.15)
    if ear is not None and ear < 0.15:
        return "Inattentive", 0.90, "Eyes closed or looking down"

    # Check for extreme head turn away from screen (|yaw| > 18 deg)
    if head_yaw is not None and abs(head_yaw) > 18.0:
        conf = min(0.95, 0.70 + (abs(head_yaw) - 18.0) * 0.02)
        return "Inattentive", conf, f"Head turned away ({head_yaw:+.1f}°)"

    # Check for head tilted down toward phone/desk (pitch < -14 deg)
    if head_pitch is not None and head_pitch < -14.0:
        conf = min(0.95, 0.70 + (abs(head_pitch) - 14.0) * 0.02)
        return "Inattentive", conf, f"Head tilted down ({head_pitch:+.1f}°)"

    # Check for extreme iris gaze away from screen (iris_gaze < 0.28 or > 0.72)
    if iris_gaze is not None and (iris_gaze < 0.28 or iris_gaze > 0.72):
        return "Inattentive", 0.80, "Gaze directed away from screen"

    # If the user is facing the screen with open eyes and forward gaze,
    # calibrate the probability so it doesn't get trapped by static facial anatomy.
    facing_screen = (
        (head_yaw is None or abs(head_yaw) <= 12.0)
        and (head_pitch is None or abs(head_pitch) <= 12.0)
        and (ear is None or ear >= 0.20)
        and (iris_gaze is None or 0.38 <= iris_gaze <= 0.62)
    )

    effective_prob = attentive_probability
    if facing_screen and (head_yaw is not None or ear is not None):
        # Behavioral cues confirm user is looking at screen:
        # Boost attentive probability away from the 0.50 noise zone
        effective_prob = max(attentive_probability, 0.72)

    confidence = max(effective_prob, 1 - effective_prob)
    if confidence < confidence_threshold:
        return "Uncertain", confidence, "Probability below confidence threshold"

    prediction = "Attentive" if effective_prob >= 0.5 else "Inattentive"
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
