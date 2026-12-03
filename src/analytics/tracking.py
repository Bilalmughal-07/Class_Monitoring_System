"""Anonymous multi-face tracking, temporal blink modeling, and neutral calibration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.data.feature_contract import compute_gaze_on_screen_indicator


def intersection_over_union(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    """Compute IoU between two (x, y, w, h) normalized bounding boxes."""
    left_x, left_y, left_w, left_h = left
    right_x, right_y, right_w, right_h = right
    x1 = max(left_x, right_x)
    y1 = max(left_y, right_y)
    x2 = min(left_x + left_w, right_x + right_w)
    y2 = min(left_y + left_h, right_y + right_h)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = left_w * left_h + right_w * right_h - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class TrackState:
    """Anonymous temporary track state for short-term temporal continuity."""

    track_id: int
    temporary_face_id: str
    last_seen_ms: int
    last_bbox: tuple[float, float, float, float]
    # Running neutral calibration samples
    calibration_samples: list[dict[str, float]] = field(default_factory=list)
    baseline_eye_dist: float | None = None
    baseline_pitch: float | None = None
    baseline_yaw: float | None = None
    baseline_roll: float | None = None
    # Temporal blink & drowsiness state
    closed_start_ms: int | None = None
    closed_duration_ms: int = 0
    is_blinking: bool = False
    is_drowsy: bool = False
    # Smoothed probabilities & predictions
    probability_history: list[float] = field(default_factory=list)
    last_prediction: str = "Uncertain"
    last_confidence: float | None = None
    last_ear: float | None = None
    last_iris_gaze: float | None = None
    last_iris_gaze_v: float | None = None
    has_iris_landmarks: bool = False


class FaceTracker:
    """Anonymous IoU tracker with adaptive neutral pose calibration and blink state."""

    def __init__(
        self,
        *,
        track_timeout_ms: int = 1500,
        min_iou_match: float = 0.20,
        max_calibration_samples: int = 20,
        max_history: int = 5,
    ) -> None:
        self.track_timeout_ms = int(track_timeout_ms)
        self.min_iou_match = float(min_iou_match)
        self.max_calibration_samples = int(max_calibration_samples)
        self.max_history = int(max_history)
        self.tracks: dict[int, TrackState] = {}
        self.next_track_id = 1

    def assign_tracks(
        self,
        observations: list[dict[str, Any]],
        timestamp_ms: int,
    ) -> list[dict[str, Any]]:
        """Match observations to active tracks via bounding-box IoU.

        Enforces anonymity: IDs are session-local temporary tokens (Face 1, Face 2).
        """
        # Purge timed-out tracks
        active = {
            t_id: t
            for t_id, t in self.tracks.items()
            if (timestamp_ms - t.last_seen_ms) <= self.track_timeout_ms
        }
        self.tracks = active

        candidate_pairs: list[tuple[float, int, int]] = []
        for obs_idx, obs in enumerate(observations):
            bbox = tuple(obs["bbox"])
            for t_id, track in self.tracks.items():
                iou = intersection_over_union(bbox, track.last_bbox)
                if iou >= self.min_iou_match:
                    candidate_pairs.append((iou, t_id, obs_idx))

        candidate_pairs.sort(reverse=True)
        assigned_tracks: set[int] = set()
        assigned_obs: set[int] = set()
        assignments: dict[int, int] = {}

        for _iou, t_id, obs_idx in candidate_pairs:
            if t_id in assigned_tracks or obs_idx in assigned_obs:
                continue
            assigned_tracks.add(t_id)
            assigned_obs.add(obs_idx)
            assignments[obs_idx] = t_id

        for obs_idx, obs in enumerate(observations):
            bbox = tuple(obs["bbox"])
            if obs_idx in assignments:
                t_id = assignments[obs_idx]
                track = self.tracks[t_id]
                track.last_seen_ms = timestamp_ms
                track.last_bbox = bbox
            else:
                t_id = self.next_track_id
                self.next_track_id += 1
                track = TrackState(
                    track_id=t_id,
                    temporary_face_id=f"Face {t_id}",
                    last_seen_ms=timestamp_ms,
                    last_bbox=bbox,
                )
                self.tracks[t_id] = track

            obs["temporary_face_id"] = track.temporary_face_id
            obs["temporary_face_index"] = track.track_id

        return observations

    def update_track_behavior(
        self,
        observation: dict[str, Any],
        timestamp_ms: int,
    ) -> TrackState:
        """Update blink duration, drowsiness flags, and neutral calibration."""
        t_id = observation.get("temporary_face_index")
        if t_id not in self.tracks:
            # Fallback for untracked observation
            track = TrackState(
                track_id=t_id or 1,
                temporary_face_id=observation.get("temporary_face_id", "Face 1"),
                last_seen_ms=timestamp_ms,
                last_bbox=tuple(observation.get("bbox", (0.0, 0.0, 0.0, 0.0))),
            )
            self.tracks[track.track_id] = track
        else:
            track = self.tracks[t_id]

        # 1. Blink & drowsiness temporal state machine
        ear = observation.get("ear")
        track.last_ear = float(ear) if ear is not None else None
        gaze_h = observation.get("iris_gaze")
        gaze_v = observation.get("iris_gaze_v")
        track.last_iris_gaze = float(gaze_h) if gaze_h is not None else None
        track.last_iris_gaze_v = float(gaze_v) if gaze_v is not None else None
        if "has_iris_landmarks" in observation:
            track.has_iris_landmarks = bool(observation["has_iris_landmarks"])
        elif gaze_h is not None:
            track.has_iris_landmarks = True

        if ear is not None and ear < 0.16:
            if track.closed_start_ms is None:
                track.closed_start_ms = timestamp_ms
            track.closed_duration_ms = max(0, timestamp_ms - track.closed_start_ms)
            track.is_blinking = track.closed_duration_ms < 450
            track.is_drowsy = track.closed_duration_ms >= 1200
        else:
            track.closed_start_ms = None
            track.closed_duration_ms = 0
            track.is_blinking = False
            track.is_drowsy = False

        # 2. Adaptive neutral pose calibration
        quality_score = float(observation.get("quality_score", 0.0))
        pose = observation.get("head_pose") or {}
        pitch = pose.get("pitch")
        yaw = pose.get("yaw")
        roll = pose.get("roll")
        features = observation.get("features") or {}
        eye_dist = features.get("eye_distance_rel")

        if (
            quality_score >= 0.60
            and pitch is not None
            and yaw is not None
            and abs(yaw) <= 15.0
            and abs(pitch) <= 15.0
            and eye_dist is not None
            and len(track.calibration_samples) < self.max_calibration_samples
        ):
            track.calibration_samples.append(
                {
                    "eye_dist": float(eye_dist),
                    "pitch": float(pitch),
                    "yaw": float(yaw),
                    "roll": float(roll or 0.0),
                }
            )
            if len(track.calibration_samples) >= 5:
                track.baseline_eye_dist = float(
                    np.median([c["eye_dist"] for c in track.calibration_samples])
                )
                track.baseline_pitch = float(
                    np.median([c["pitch"] for c in track.calibration_samples])
                )
                track.baseline_yaw = float(
                    np.median([c["yaw"] for c in track.calibration_samples])
                )
                track.baseline_roll = float(
                    np.median([c["roll"] for c in track.calibration_samples])
                )

        return track

    def get_calibrated_features(
        self,
        features: dict[str, float],
        track_id: int,
    ) -> dict[str, float]:
        """Apply track-level neutral calibration to harmonize with training contract."""
        track = self.tracks.get(track_id)
        if track is None or len(track.calibration_samples) < 5:
            return dict(features)

        calibrated = dict(features)
        # 1. Scale eye distance to Mendeley contract baseline (~0.425)
        if track.baseline_eye_dist and track.baseline_eye_dist > 0.15:
            scale = 0.425 / track.baseline_eye_dist
            calibrated["eye_distance_rel"] = float(calibrated["eye_distance_rel"] * scale)

        # 2. Subtract neutral posture baseline
        if track.baseline_pitch is not None and "head_pitch" in calibrated:
            calibrated["head_pitch"] = float(calibrated["head_pitch"] - track.baseline_pitch)
        if track.baseline_yaw is not None and "head_yaw" in calibrated:
            calibrated["head_yaw"] = float(calibrated["head_yaw"] - track.baseline_yaw)
        if track.baseline_roll is not None and "head_roll" in calibrated:
            calibrated["head_roll"] = float(calibrated["head_roll"] - track.baseline_roll)

        # 3. Recompute gaze_on_screen using neutral-calibrated pose if iris landmarks exist
        if "gaze_on_screen" in calibrated and track.has_iris_landmarks:
            calibrated["gaze_on_screen"] = compute_gaze_on_screen_indicator(
                has_iris_landmarks=True,
                ear=track.last_ear,
                iris_gaze=track.last_iris_gaze,
                iris_gaze_v=track.last_iris_gaze_v,
                head_yaw=calibrated.get("head_yaw"),
                head_pitch=calibrated.get("head_pitch"),
            )

        return calibrated

    def smooth_probability(self, track_id: int, attentive_prob: float) -> float:
        """Compute running moving average of probability over recent observations."""
        track = self.tracks.get(track_id)
        if track is None:
            return attentive_prob

        track.probability_history.append(attentive_prob)
        if len(track.probability_history) > self.max_history:
            track.probability_history.pop(0)

        return float(sum(track.probability_history) / len(track.probability_history))

    def record_prediction(
        self,
        track_id: int,
        prediction: str,
        confidence: float | None,
    ) -> None:
        """Record the final class and confidence for temporal continuity."""
        track = self.tracks.get(track_id)
        if track is not None:
            track.last_prediction = prediction
            track.last_confidence = confidence
