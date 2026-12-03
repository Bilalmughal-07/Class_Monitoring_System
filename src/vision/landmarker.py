"""MediaPipe Face, Hand, and Object detector lifecycles and timestamps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp


class _VideoTaskRunnerBase:
    """Shared lifecycle and monotonic-timestamp guard for MediaPipe VIDEO tasks."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self._detector: Any = None
        self._last_timestamp_ms = -1

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def _next_timestamp(self, timestamp_ms: int) -> int:
        ts = int(timestamp_ms)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def _prepare_image(self, frame_bgr: Any, timestamp_ms: int) -> tuple[Any, int]:
        if self._detector is None:
            raise RuntimeError(f"{type(self).__name__} must be used as a context manager")
        ts = self._next_timestamp(timestamp_ms)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts


class FaceLandmarkerRunner(_VideoTaskRunnerBase):
    """Load one MediaPipe FaceLandmarker per job and enforce monotonic timestamps."""

    def __init__(self, model_path: str | Path, *, num_faces: int = 10) -> None:
        super().__init__(model_path)
        self.num_faces = num_faces

    def __enter__(self) -> "FaceLandmarkerRunner":
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=self.num_faces,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        return self

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> list[list[Any]]:
        image, ts = self._prepare_image(frame_bgr, timestamp_ms)
        result = self._detector.detect_for_video(image, ts)
        return [list(face) for face in result.face_landmarks]


class HandLandmarkerRunner(_VideoTaskRunnerBase):
    """Load one MediaPipe HandLandmarker per job for multi-modal hand tracking."""

    def __init__(self, model_path: str | Path, *, num_hands: int = 4) -> None:
        super().__init__(model_path)
        self.num_hands = num_hands

    def __enter__(self) -> "HandLandmarkerRunner":
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        return self

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> list[list[Any]]:
        image, ts = self._prepare_image(frame_bgr, timestamp_ms)
        result = self._detector.detect_for_video(image, ts)
        return [list(hand) for hand in result.hand_landmarks]


class ObjectDetectorRunner(_VideoTaskRunnerBase):
    """Load MediaPipe ObjectDetector (COCO EfficientDet-Lite0) for phone detection."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        max_results: int = 5,
        score_threshold: float = 0.40,
        category_allowlist: list[str] | None = None,
    ) -> None:
        super().__init__(model_path)
        self.max_results = max_results
        self.score_threshold = score_threshold
        self.category_allowlist = (
            list(category_allowlist) if category_allowlist is not None else ["cell phone"]
        )

    def __enter__(self) -> "ObjectDetectorRunner":
        options = mp.tasks.vision.ObjectDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=self.model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            max_results=self.max_results,
            score_threshold=self.score_threshold,
            category_allowlist=self.category_allowlist,
        )
        self._detector = mp.tasks.vision.ObjectDetector.create_from_options(options)
        self._last_timestamp_ms = -1
        return self

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> list[dict[str, Any]]:
        image, ts = self._prepare_image(frame_bgr, timestamp_ms)
        height, width = frame_bgr.shape[:2]
        result = self._detector.detect_for_video(image, ts)
        detections: list[dict[str, Any]] = []
        for det in result.detections:
            if not det.categories:
                continue
            top = det.categories[0]
            box = det.bounding_box
            nx = max(0.0, min(1.0, box.origin_x / max(width, 1)))
            ny = max(0.0, min(1.0, box.origin_y / max(height, 1)))
            nw = max(0.0, min(1.0 - nx, box.width / max(width, 1)))
            nh = max(0.0, min(1.0 - ny, box.height / max(height, 1)))
            detections.append(
                {
                    "label": str(top.category_name or ""),
                    "score": float(top.score),
                    "bbox": (nx, ny, nw, nh),
                }
            )
        return detections
