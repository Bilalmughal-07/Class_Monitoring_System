from src.vision.quality import assess_face_quality


def test_quality_rejects_tiny_face():
    landmarks = [{"x": 0.1 + i * 0.00001, "y": 0.1 + i * 0.00001} for i in range(200)]
    result = assess_face_quality(landmarks)
    assert result.accepted is False
    assert result.reason == "face_too_small_or_invalid_bbox"


def test_quality_accepts_sufficient_face_extent():
    landmarks = [{"x": 0.2 + (i % 20) * 0.02, "y": 0.2 + (i % 20) * 0.02} for i in range(200)]
    result = assess_face_quality(landmarks)
    assert result.accepted is True
    assert 0 < result.score <= 1
