"""Configuration loading with validation for safe runtime defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RuntimeSettings:
    frame_sampling_fps: float
    window_seconds: float
    window_overlap_seconds: float
    confidence_threshold: float
    min_quality_score: float


@dataclass(frozen=True)
class LiveSettings:
    inference_fps: float
    display_width: int
    max_faces: int
    recording_fps: float
    max_pending_frames: int
    max_live_latency_seconds: float


@dataclass(frozen=True)
class PrivacySettings:
    retain_face_images: bool
    persist_identity: bool
    recognition_enabled: bool


@dataclass(frozen=True)
class Settings:
    project_name: str
    runtime: RuntimeSettings
    live: LiveSettings
    privacy: PrivacySettings

    def validate(self) -> None:
        if self.runtime.frame_sampling_fps <= 0:
            raise ValueError("frame_sampling_fps must be positive")
        if self.runtime.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not 0 <= self.runtime.window_overlap_seconds < self.runtime.window_seconds:
            raise ValueError("window_overlap_seconds must be >= 0 and less than window_seconds")
        if not 0.5 <= self.runtime.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0.5 and 1")
        if not 0 <= self.runtime.min_quality_score <= 1:
            raise ValueError("min_quality_score must be between 0 and 1")
        if self.live.inference_fps <= 0:
            raise ValueError("live.inference_fps must be positive")
        if self.live.display_width < 160:
            raise ValueError("live.display_width must be at least 160 pixels")
        if self.live.max_faces <= 0:
            raise ValueError("live.max_faces must be positive")
        if self.live.recording_fps <= 0:
            raise ValueError("live.recording_fps must be positive")
        if self.live.max_pending_frames <= 0:
            raise ValueError("live.max_pending_frames must be positive")
        if self.live.max_live_latency_seconds <= 0:
            raise ValueError("live.max_live_latency_seconds must be positive")
        if self.privacy.persist_identity or self.privacy.recognition_enabled:
            raise ValueError("identity persistence and recognition are prohibited")


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Missing configuration section: {name}")
    return value


def load_settings(path: str | Path = "config/settings.yaml") -> Settings:
    """Load and validate settings from YAML."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    runtime = _section(data, "runtime")
    live = _section(data, "live")
    privacy = _section(data, "privacy")
    settings = Settings(
        project_name=str(data.get("project_name", "Classroom attentiveness MVP")),
        runtime=RuntimeSettings(
            frame_sampling_fps=float(runtime["frame_sampling_fps"]),
            window_seconds=float(runtime["window_seconds"]),
            window_overlap_seconds=float(runtime["window_overlap_seconds"]),
            confidence_threshold=float(runtime["confidence_threshold"]),
            min_quality_score=float(runtime["min_quality_score"]),
        ),
        live=LiveSettings(
            inference_fps=float(live["inference_fps"]),
            display_width=int(live["display_width"]),
            max_faces=int(live["max_faces"]),
            recording_fps=float(live["recording_fps"]),
            max_pending_frames=int(live["max_pending_frames"]),
            max_live_latency_seconds=float(live["max_live_latency_seconds"]),
        ),
        privacy=PrivacySettings(
            retain_face_images=bool(privacy["retain_face_images"]),
            persist_identity=bool(privacy["persist_identity"]),
            recognition_enabled=bool(privacy["recognition_enabled"]),
        ),
    )
    settings.validate()
    return settings
