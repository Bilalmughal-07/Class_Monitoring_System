"""Frame-level feature extraction from anonymous MediaPipe face landmarks."""

from __future__ import annotations

from math import hypot
from typing import Any, Sequence

from src.data.feature_contract import FEATURE_NAMES, adapt_runtime_landmarks
from src.vision.head_pose import estimate_head_pose
from src.vision.quality import assess_face_quality


def compute_ear(landmarks: Sequence[Any]) -> float | None:
    """Compute Eye Aspect Ratio (EAR) across both eyes for drowsiness/blink detection."""
    if len(landmarks) < 387:
        return None
    try:
        def pt(idx: int) -> tuple[float, float]:
            p = landmarks[idx]
            if isinstance(p, dict):
                return (float(p["x"]), float(p["y"]))
            return (float(p.x), float(p.y))

        def dist(i1: int, i2: int) -> float:
            p1, p2 = pt(i1), pt(i2)
            return hypot(p1[0] - p2[0], p1[1] - p2[1])

        left_ear = dist(159, 145) / (dist(33, 133) + 1e-6)
        right_ear = dist(386, 374) / (dist(263, 362) + 1e-6)
        return float((left_ear + right_ear) / 2.0)
    except Exception:
        return None


def compute_iris_gaze(landmarks: Sequence[Any]) -> float | None:
    """Compute horizontal iris center ratio relative to eye corners (0.5 is centered)."""
    h_gaze, _ = compute_iris_gaze_2d(landmarks)
    return h_gaze


def compute_iris_gaze_2d(landmarks: Sequence[Any]) -> tuple[float | None, float | None]:
    """Compute 2D iris gaze ratios (horizontal and vertical relative to eye bounds).

    Returns:
        tuple (gaze_h, gaze_v):
        - gaze_h: 0.5 is centered horizontally, <0.38 is looking left, >0.62 is looking right.
        - gaze_v: ~0.45-0.55 is centered vertically, >0.65 is looking down (phone/desk),
                  <0.35 is looking up (ceiling).
    """
    if len(landmarks) < 478:
        return None, None
    try:
        def pt(idx: int) -> tuple[float, float]:
            p = landmarks[idx]
            if isinstance(p, dict):
                return (float(p["x"]), float(p["y"]))
            return (float(p.x), float(p.y))

        def dist(i1: int, i2: int) -> float:
            p1, p2 = pt(i1), pt(i2)
            return hypot(p1[0] - p2[0], p1[1] - p2[1])

        # Horizontal: distance from iris to inner eye corner / total eye width
        left_gaze_h = dist(468, 133) / (dist(33, 133) + 1e-6)
        right_gaze_h = dist(473, 362) / (dist(263, 362) + 1e-6)
        gaze_h = float((left_gaze_h + right_gaze_h) / 2.0)

        # Vertical: (iris_y - upper_eyelid_y) / (lower_eyelid_y - upper_eyelid_y)
        # Left eye: upper 159, lower 145, iris 468
        p159, p145, p468 = pt(159), pt(145), pt(468)
        left_eye_open_h = p145[1] - p159[1]
        left_gaze_v = (p468[1] - p159[1]) / (left_eye_open_h + 1e-6) if left_eye_open_h > 0 else 0.5

        # Right eye: upper 386, lower 374, iris 473
        p386, p374, p473 = pt(386), pt(374), pt(473)
        right_eye_open_h = p374[1] - p386[1]
        right_gaze_v = (
            (p473[1] - p386[1]) / (right_eye_open_h + 1e-6)
            if right_eye_open_h > 0
            else 0.5
        )

        gaze_v = float((left_gaze_v + right_gaze_v) / 2.0)
        return gaze_h, gaze_v
    except Exception:
        return None, None


def extract_frame_features(
    frame_bgr: Any,
    *,
    timestamp_ms: int,
    landmarker: Any,
) -> list[dict[str, Any]]:
    """Return one anonymous feature record per detected face."""

    faces = landmarker.detect(frame_bgr, timestamp_ms)
    records: list[dict[str, Any]] = []
    face_count = len(faces)
    frame_height, frame_width = getattr(frame_bgr, "shape", (0, 0))[:2]
    for temporary_face_index, landmarks in enumerate(faces):
        quality = assess_face_quality(landmarks, frame_bgr=frame_bgr)
        head_pose = (
            estimate_head_pose(
                landmarks,
                frame_width=int(frame_width),
                frame_height=int(frame_height),
            )
            if frame_width and frame_height
            else None
        )
        head_pose_reason = "ok" if head_pose is not None else "head_pose_unavailable"
        diagnostics = {
            "head_pose_reason": head_pose_reason,
            "head_pose_method": head_pose.method if head_pose is not None else "solvePnP",
        }
        ear = compute_ear(landmarks)
        iris_gaze, iris_gaze_v = compute_iris_gaze_2d(landmarks)
        if not quality.accepted:
            records.append(
                {
                    "timestamp_ms": int(timestamp_ms),
                    "temporary_face_index": temporary_face_index,
                    "quality_score": quality.score,
                    "quality_reason": quality.reason,
                    "bbox": quality.bbox,
                    "head_pose": head_pose.as_dict() if head_pose else None,
                    "head_pose_reason": head_pose_reason,
                    "diagnostics": diagnostics,
                    "ear": ear,
                    "iris_gaze": iris_gaze,
                    "iris_gaze_v": iris_gaze_v,
                    "features": None,
                }
            )
            continue
        features = adapt_runtime_landmarks(
            landmarks,
            face_count=face_count,
            head_pose=head_pose,
        )
        if tuple(features) != FEATURE_NAMES:
            raise ValueError("Runtime extractor returned a feature schema mismatch")
        records.append(
            {
                "timestamp_ms": int(timestamp_ms),
                "temporary_face_index": temporary_face_index,
                "quality_score": quality.score,
                "quality_reason": quality.reason,
                "bbox": quality.bbox,
                "head_pose": head_pose.as_dict() if head_pose else None,
                "head_pose_reason": head_pose_reason,
                "diagnostics": diagnostics,
                "ear": ear,
                "iris_gaze": iris_gaze,
                "iris_gaze_v": iris_gaze_v,
                "features": features,
            }
        )
    return records
