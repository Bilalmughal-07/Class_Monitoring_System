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
    assert records[0]["temporary_face_index"] == 0
    assert records[0]["head_pose_reason"] == "head_pose_unavailable"
    assert all(np.isnan(records[0]["features"][name]) for name in FEATURE_NAMES[-3:])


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
    assert all(np.isfinite(features[name]) for name in FEATURE_NAMES[-3:])
