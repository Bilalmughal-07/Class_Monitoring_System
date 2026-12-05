import numpy as np

from src.data.feature_contract import FEATURE_NAMES
from src.vision.feature_extractor import extract_frame_features


class FakeLandmarker:
    def detect(self, frame_bgr, timestamp_ms):
        del frame_bgr, timestamp_ms
        landmarks = [
            {"x": 0.2 + (index % 20) * 0.02, "y": 0.2 + (index % 20) * 0.02}
            for index in range(300)
        ]
        return [landmarks]


def test_extractor_emits_runtime_contract_for_valid_face():
    records = extract_frame_features(
        frame_bgr=object(),
        timestamp_ms=1200,
        landmarker=FakeLandmarker(),
    )
    assert len(records) == 1
    assert records[0]["features"] is not None
    assert tuple(records[0]["features"]) == FEATURE_NAMES
    assert records[0]["quality_reason"] == "ok"
    assert records[0]["sharpness"] is None
    assert records[0]["raw_sharpness"] is None
    assert records[0]["temporary_face_index"] == 0
    assert records[0]["head_pose_reason"] == "head_pose_unavailable"
    pose_cols = ("head_pitch", "head_yaw", "head_roll")
    assert all(np.isnan(records[0]["features"][name]) for name in pose_cols)


def test_extractor_reports_face_crop_sharpness():
    frame = np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    records = extract_frame_features(
        frame_bgr=frame,
        timestamp_ms=1200,
        landmarker=FakeLandmarker(),
    )

    assert records[0]["sharpness"] is not None
    assert records[0]["sharpness"] > 20.0
    assert records[0]["raw_sharpness"] is not None


def test_extractor_accepts_configured_sharpness_cutoff():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for x in range(0, 640, 8):
        frame[:, x : x + 3] = 255

    records = extract_frame_features(
        frame_bgr=frame,
        timestamp_ms=1200,
        landmarker=FakeLandmarker(),
        min_sharpness=1e9,
    )

    assert records[0]["features"] is None
    assert records[0]["quality_reason"] == "face_low_sharpness"
    assert records[0]["sharpness"] is not None
    assert records[0]["raw_sharpness"] is not None


def test_extractor_emits_numeric_head_pose_features_for_synthetic_face():
    records = extract_frame_features(
        frame_bgr=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp_ms=1200,
        landmarker=FakeLandmarker(),
    )
    features = records[0]["features"]
    assert tuple(features) == FEATURE_NAMES
    assert records[0]["head_pose"] is not None
    assert records[0]["head_pose_reason"] == "ok"
    pose_cols = ("head_pitch", "head_yaw", "head_roll")
    assert all(np.isfinite(features[name]) for name in pose_cols)


def test_extractor_associates_hands_and_phones_across_multiple_faces():
    class TwoFaceLandmarker:
        def detect(self, frame_bgr, timestamp_ms):
            del frame_bgr, timestamp_ms
            left_face = [
                {"x": 0.1 + (idx % 10) * 0.02, "y": 0.1 + (idx // 10) * 0.01}
                for idx in range(478)
            ]
            right_face = [
                {"x": 0.6 + (idx % 10) * 0.02, "y": 0.1 + (idx // 10) * 0.01}
                for idx in range(478)
            ]
            return [left_face, right_face]

    class MockHandLandmarker:
        def detect(self, frame_bgr, timestamp_ms):
            del frame_bgr, timestamp_ms
            # Hand positioned near the right-side student holding a phone
            return [[{"x": 0.68, "y": 0.55} for _ in range(21)]]

    class MockObjectDetector:
        def detect(self, frame_bgr, timestamp_ms):
            del frame_bgr, timestamp_ms
            return [{"label": "cell phone", "score": 0.86, "bbox": (0.64, 0.50, 0.10, 0.14)}]

    records = extract_frame_features(
        frame_bgr=np.zeros((480, 640, 3), dtype=np.uint8),
        timestamp_ms=500,
        landmarker=TwoFaceLandmarker(),
        hand_landmarker=MockHandLandmarker(),
        object_detector=MockObjectDetector(),
    )
    assert len(records) == 2
    assert records[0]["phone_present"] is False
    assert records[0]["hand_count"] == 0
    assert records[1]["phone_present"] is True
    assert records[1]["phone_conf"] == 0.86
    assert records[1]["hand_count"] == 1
    assert records[1]["hand_obj_interaction"] is True
    assert records[1]["features"]["phone_present"] == 1.0
    assert records[1]["features"]["right_hand_x"] == 0.68
