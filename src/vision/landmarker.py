"""MediaPipe Face Landmarker lifecycle and video timestamp handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp


class FaceLandmarkerRunner:
    """Load one MediaPipe landmarker per job and enforce monotonic timestamps."""

    def __init__(self, model_path: str | Path, *, num_faces: int = 10) -> None:
        self.model_path = str(model_path)
        self.num_faces = num_faces
        self._landmarker: Any = None
        self._last_timestamp_ms = -1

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
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, frame_bgr: Any, timestamp_ms: int) -> list[list[Any]]:
        if self._landmarker is None:
            raise RuntimeError("FaceLandmarkerRunner must be used as a context manager")
        timestamp_ms = int(timestamp_ms)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return [list(face) for face in result.face_landmarks]
