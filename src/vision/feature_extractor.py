"""Frame-level feature extraction from anonymous MediaPipe face landmarks."""

from __future__ import annotations

from typing import Any

from src.data.feature_contract import FEATURE_NAMES, adapt_runtime_landmarks
from src.vision.head_pose import estimate_head_pose
from src.vision.quality import assess_face_quality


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
        quality = assess_face_quality(landmarks)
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
                "features": features,
            }
        )
    return records
