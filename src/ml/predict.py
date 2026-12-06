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
    iris_gaze_v: float | None = None,
    eye_closed_duration_ms: int = 0,
    is_blinking: bool = False,
    is_drowsy: bool = False,
    previous_prediction: str | None = None,
    baseline_yaw: float | None = None,
    baseline_pitch: float | None = None,
    phone_present: bool = False,
    phone_conf: float = 0.0,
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

    # 2. Subtract neutral posture baseline if available
    norm_yaw = (
        head_yaw - baseline_yaw
        if (head_yaw is not None and baseline_yaw is not None)
        else head_yaw
    )
    norm_pitch = (
        head_pitch - baseline_pitch
        if (head_pitch is not None and baseline_pitch is not None)
        else head_pitch
    )

    # 3. Temporal blink vs. sustained eye closure (drowsiness)
    if ear is not None and ear < 0.15:
        if is_drowsy or eye_closed_duration_ms >= 1200:
            return "Inattentive", 0.95, "Eyes closed / drowsiness (sustained)"
        if is_blinking or (0 < eye_closed_duration_ms < 450):
            # Natural momentary blink: preserve previous attentive status
            if previous_prediction == "Attentive":
                return "Attentive", 0.80, ""
            if previous_prediction == "Inattentive":
                return "Inattentive", 0.80, ""
        # Single-frame observation or untracked duration: conservative fallback
        return "Inattentive", 0.90, "Eyes closed or looking down"

    # 4. Extreme head pose overrides
    # Extreme head yaw away from screen (|yaw| > 18 deg)
    if norm_yaw is not None and abs(norm_yaw) > 18.0:
        conf = min(0.95, 0.70 + (abs(norm_yaw) - 18.0) * 0.02)
        return "Inattentive", conf, f"Head turned away ({norm_yaw:+.1f}°)"

    # Extreme pitch down toward desk/phone (pitch < -14 deg)
    if norm_pitch is not None and norm_pitch < -14.0:
        conf = min(0.95, 0.70 + (abs(norm_pitch) - 14.0) * 0.02)
        return "Inattentive", conf, f"Head tilted down ({norm_pitch:+.1f}°)"

    # Extreme pitch up toward ceiling (pitch > 22 deg)
    if norm_pitch is not None and norm_pitch > 22.0:
        conf = min(0.95, 0.70 + (norm_pitch - 22.0) * 0.02)
        return "Inattentive", conf, f"Head tilted up ({norm_pitch:+.1f}°)"

    # 5. Phone distraction and gaze overrides (multi-modal Option A + 2D iris gaze)
    if phone_present and phone_conf >= 0.60:
        conf = min(0.95, max(0.80, float(phone_conf)))
        return "Inattentive", conf, f"Cell phone detected ({phone_conf * 100:.0f}%)"
    if iris_gaze is not None and (iris_gaze < 0.28 or iris_gaze > 0.72):
        return "Inattentive", 0.80, "Gaze directed away from screen"
    if iris_gaze_v is not None and iris_gaze_v > 0.75:
        return "Inattentive", 0.80, "Gaze directed down toward desk/phone"
    if iris_gaze_v is not None and iris_gaze_v < 0.25:
        return "Inattentive", 0.75, "Gaze directed upward away from screen"

    # 6. Behavioral screen-facing calibration
    facing_screen = (
        not phone_present
        and (norm_yaw is None or abs(norm_yaw) <= 12.0)
        and (norm_pitch is None or abs(norm_pitch) <= 12.0)
        and (ear is None or ear >= 0.20)
        and (iris_gaze is None or 0.38 <= iris_gaze <= 0.62)
        and (iris_gaze_v is None or 0.35 <= iris_gaze_v <= 0.65)
    )

    effective_prob = attentive_probability
    if facing_screen and (norm_yaw is not None or ear is not None):
        # Behavioral cues confirm user is looking at screen:
        # Boost attentive probability away from the 0.50 noise zone
        effective_prob = max(attentive_probability, 0.72)
    elif norm_yaw is not None and 12.0 < abs(norm_yaw) <= 18.0:
        # Smooth transitional decay between 12 and 18 deg
        yaw_decay = (18.0 - abs(norm_yaw)) / 6.0
        effective_prob = 0.50 + (effective_prob - 0.50) * max(0.0, yaw_decay)
    elif norm_pitch is not None and -14.0 <= norm_pitch < -10.0:
        # Smooth transitional decay for pitch between -10 and -14 deg
        pitch_decay = (norm_pitch - (-14.0)) / 4.0
        effective_prob = 0.50 + (effective_prob - 0.50) * max(0.0, pitch_decay)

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
