from src.vision.head_pose import estimate_head_pose


def test_head_pose_rejects_incomplete_landmarks():
    assert estimate_head_pose([], frame_width=640, frame_height=480) is None


def test_head_pose_returns_degree_valued_pitch_yaw_roll():
    landmarks = [
        {"x": 0.2 + (index % 20) * 0.02, "y": 0.2 + (index % 20) * 0.02}
        for index in range(300)
    ]
    pose = estimate_head_pose(landmarks, frame_width=640, frame_height=480)
    assert pose is not None
    assert list(pose.as_dict())[:3] == ["pitch", "yaw", "roll"]
    assert all(isinstance(value, float) for value in (pose.pitch, pose.yaw, pose.roll))
    assert all(-180.0 <= value <= 180.0 for value in (pose.pitch, pose.yaw, pose.roll))
    assert abs(pose.pitch) <= 90.0
