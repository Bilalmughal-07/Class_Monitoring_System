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


def test_behavioral_gate_transient_blink_maintains_attentive():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        ear=0.10,  # Eyes closed in this frame
        eye_closed_duration_ms=200,  # 200ms blink duration
        is_blinking=True,
        previous_prediction="Attentive",
    )
    assert pred == "Attentive"
    assert conf >= 0.70
    assert reason == ""


def test_behavioral_gate_sustained_eye_closure_flags_drowsy():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        ear=0.10,
        eye_closed_duration_ms=1500,  # 1.5 seconds closed
        is_drowsy=True,
        previous_prediction="Attentive",
    )
    assert pred == "Inattentive"
    assert conf >= 0.90
    assert "drowsiness" in reason


def test_behavioral_gate_head_tilted_up():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        head_pitch=26.0,  # Looking at ceiling
    )
    assert pred == "Inattentive"
    assert conf >= 0.70
    assert "Head tilted up" in reason


def test_behavioral_gate_vertical_gaze_down():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        iris_gaze_v=0.82,  # Gaze directed down at phone
    )
    assert pred == "Inattentive"
    assert conf >= 0.75
    assert "Gaze directed down" in reason


def test_behavioral_gate_vertical_gaze_up():
    pred, conf, reason = classify_probability_with_reason(
        0.75,
        quality_score=0.90,
        confidence_threshold=0.52,
        iris_gaze_v=0.18,  # Gaze directed up
    )
    assert pred == "Inattentive"
    assert conf >= 0.70
    assert "Gaze directed upward" in reason


def test_adaptive_neutral_calibration_and_scaling():
    from src.analytics.tracking import FaceTracker

    tracker = FaceTracker(track_timeout_ms=2000)
    for i in range(7):
        obs = [
            {
                "bbox": (0.2, 0.2, 0.3, 0.3),
                "quality_score": 0.85,
                "head_pose": {"pitch": -8.0, "yaw": 2.0, "roll": 0.0},
                "ear": 0.28,
                "features": {
                    "eye_distance_rel": 0.30,
                    "head_pitch": -8.0,
                    "head_yaw": 2.0,
                    "head_roll": 0.0,
                },
            }
        ]
        tracker.assign_tracks(obs, timestamp_ms=i * 100)
        tracker.update_track_behavior(obs[0], timestamp_ms=i * 100)

    track = tracker.tracks[1]
    assert track.baseline_pitch == -8.0
    assert track.baseline_yaw == 2.0
    assert track.baseline_eye_dist == 0.30

    # Calibrated features should zero out the -8.0 deg baseline pitch and scale eye distance
    raw_feats = {
        "head_pitch": -8.0,
        "head_yaw": 2.0,
        "head_roll": 0.0,
        "eye_distance_rel": 0.30,
    }
    calibrated = tracker.get_calibrated_features(raw_feats, track_id=1)
    assert abs(calibrated["head_pitch"]) < 1e-4
    assert abs(calibrated["head_yaw"]) < 1e-4
    # Scaled eye distance: 0.30 * (0.425 / 0.30) = 0.425
    assert abs(calibrated["eye_distance_rel"] - 0.425) < 1e-4


def test_face_quality_sharpness_with_blur():
    import cv2
    import numpy as np

    from src.vision.quality import assess_face_quality

    # Create synthetic textured face
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    for i in range(10, 190, 5):
        cv2.line(img, (i, 10), (i, 190), (255, 255, 255), 2)

    landmarks = [{"x": 0.1 + (i % 20) * 0.04, "y": 0.1 + (i % 20) * 0.04} for i in range(200)]

    sharp_quality = assess_face_quality(landmarks, frame_bgr=img)
    assert sharp_quality.accepted
    assert sharp_quality.sharpness is not None and sharp_quality.sharpness > 50.0

    # Severely blur the image
    blurred_img = cv2.GaussianBlur(img, (31, 31), 0)
    blurred_quality = assess_face_quality(landmarks, frame_bgr=blurred_img, min_sharpness=30.0)
    assert not blurred_quality.accepted
    assert blurred_quality.reason == "face_motion_blurred"


def test_behavioral_gate_phone_detected_overrides_to_inattentive():
    pred, conf, reason = classify_probability_with_reason(
        0.78,
        quality_score=0.90,
        confidence_threshold=0.52,
        ear=0.28,
        head_yaw=1.0,
        head_pitch=0.0,
        iris_gaze=0.50,
        phone_present=True,
        phone_conf=0.82,
    )
    assert pred == "Inattentive"
    assert conf >= 0.80
    assert "Cell phone detected" in reason

