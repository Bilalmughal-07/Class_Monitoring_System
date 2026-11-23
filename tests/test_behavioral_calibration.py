"""Tests for behavioral feature extraction, behavioral gates, and calibration."""

from src.ml.predict import classify_probability_with_reason
from src.vision.feature_extractor import compute_ear, compute_iris_gaze


def test_behavioral_gate_facing_screen_boosts_attentive():
    pred, conf, reason = classify_probability_with_reason(
        0.52,
        quality_score=0.90,
        confidence_threshold=0.52,
        ear=0.28,
        head_yaw=2.0,
        head_pitch=1.0,
        iris_gaze=0.50,
    )
    assert pred == "Attentive"
    assert conf >= 0.72
    assert reason == ""


def test_behavioral_gate_head_turned_away():
    pred, conf, reason = classify_probability_with_reason(
        0.80,  # Model mistakenly thought attentive
        quality_score=0.90,
        confidence_threshold=0.52,
        head_yaw=25.0,  # Turned 25 degrees away
    )
    assert pred == "Inattentive"
    assert conf >= 0.70
    assert "Head turned away" in reason


def test_behavioral_gate_head_tilted_down():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        head_pitch=-18.0,  # Tilted down looking at phone
    )
    assert pred == "Inattentive"
    assert conf >= 0.70
    assert "Head tilted down" in reason


def test_behavioral_gate_eyes_closed_or_drowsy():
    pred, conf, reason = classify_probability_with_reason(
        0.85,
        quality_score=0.90,
        confidence_threshold=0.52,
        ear=0.11,  # Eyes closed
    )
    assert pred == "Inattentive"
    assert conf >= 0.85
    assert "Eyes closed" in reason


def test_behavioral_gate_extreme_gaze():
    pred, conf, reason = classify_probability_with_reason(
        0.70,
        quality_score=0.90,
        confidence_threshold=0.52,
        iris_gaze=0.20,  # Gaze shifted far left
    )
    assert pred == "Inattentive"
    assert conf >= 0.75
    assert "Gaze directed away" in reason


def test_behavioral_gate_low_quality_is_uncertain():
    pred, conf, reason = classify_probability_with_reason(
        0.90,
        quality_score=0.30,  # Below minimum quality
        min_quality_score=0.50,
    )
    assert pred == "Uncertain"
    assert "Face quality below" in reason


def test_compute_ear_handles_short_landmarks():
    assert compute_ear([]) is None
    assert compute_ear([{"x": 0.1, "y": 0.2}] * 200) is None


def test_compute_iris_gaze_handles_short_landmarks():
    assert compute_iris_gaze([]) is None
    assert compute_iris_gaze([{"x": 0.1, "y": 0.2}] * 400) is None
