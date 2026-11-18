"""Head-pose estimation using MediaPipe landmarks and OpenCV ``solvePnP``.

The returned angles are degrees in the fixed ``pitch, yaw, roll`` order.  The
sign convention is the one induced by the canonical face model, OpenCV camera
coordinates, and this rotation-matrix decomposition:

``pitch = atan2(R[2, 1], R[2, 2])``
``yaw   = atan2(-R[2, 0], sqrt(R[0, 0]**2 + R[1, 0]**2))``
``roll  = atan2(R[1, 0], R[0, 0])``

Image x increases to the right and image y increases downward.  A pose failure
returns ``None`` so callers can preserve missing angles as NaN and let the
training pipeline's imputer handle them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, degrees, sqrt
from typing import Any

import cv2
import numpy as np

POSE_LANDMARK_INDEX = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "mouth_left": 61,
    "mouth_right": 291,
}

MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class HeadPose:
    pitch: float
    yaw: float
    roll: float
    method: str = "solvePnP-six-point-canonical-face"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coordinate(point: Any, axis: str) -> float:
    return float(point[axis]) if isinstance(point, dict) else float(getattr(point, axis))


def _normalize_pitch_degrees(value: float) -> float:
    """Choose the front-facing solvePnP branch for pitch."""

    if value > 90.0:
        return value - 180.0
    if value < -90.0:
        return value + 180.0
    return value


def estimate_head_pose(
    landmarks: list[Any], *, frame_width: int, frame_height: int
) -> HeadPose | None:
    """Estimate pitch, yaw, and roll in degrees; return None if solving fails."""

    if len(landmarks) <= max(POSE_LANDMARK_INDEX.values()) or frame_width <= 0 or frame_height <= 0:
        return None
    try:
        image_points = np.array(
            [
                (
                    _coordinate(landmarks[index], "x") * frame_width,
                    _coordinate(landmarks[index], "y") * frame_height,
                )
                for index in POSE_LANDMARK_INDEX.values()
            ],
            dtype=np.float64,
        )
        focal_length = float(frame_width)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, frame_width / 2.0],
                [0.0, focal_length, frame_height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        success, rotation_vector, _ = cv2.solvePnP(
            MODEL_POINTS,
            image_points,
            camera_matrix,
            np.zeros((4, 1), dtype=np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        sy = sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2)
        if sy < 1e-8:
            pitch = atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            yaw = atan2(-rotation_matrix[2, 0], sy)
            roll = 0.0
        else:
            pitch = atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            yaw = atan2(-rotation_matrix[2, 0], sy)
            roll = atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        return HeadPose(
            _normalize_pitch_degrees(degrees(pitch)),
            degrees(yaw),
            degrees(roll),
        )
    except (cv2.error, TypeError, ValueError, OverflowError):
        return None
