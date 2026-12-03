"""Automatic asset downloading and model bootstrapping for cloud deployment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


def _model_matches_contract(model_path: Path) -> bool:
    """Return True when the serialized pipeline matches the active feature schema."""
    if not model_path.exists():
        return False
    try:
        import joblib

        from src.data.feature_contract import FEATURE_NAMES

        pipeline = joblib.load(model_path)
        names = tuple(str(name) for name in getattr(pipeline, "feature_names_in_", ()))
        return names == FEATURE_NAMES
    except Exception:
        return False


def ensure_system_assets(
    root: Path | None = None,
    *,
    status_callback: Callable[[str], None] | None = None,
) -> bool:
    """Ensure MediaPipe models and the trained classifier pipeline exist.

    Downloads the official MediaPipe Face, Hand, and Object detector assets plus
    the Mendeley dataset, and (re)trains the pipeline if missing or outdated.
    """
    if root is None:
        root = Path(__file__).resolve().parents[1]

    model_path = root / "models" / "attentiveness_pipeline.joblib"
    landmarker_path = root / "models" / "face_landmarker.task"
    hand_landmarker_path = root / "models" / "hand_landmarker.task"
    object_detector_path = root / "models" / "efficientdet_lite0.tflite"
    dataset_path = root / "data" / "external" / "attention_detection_dataset_v3.csv"

    model_valid = _model_matches_contract(model_path)
    assets_present = (
        landmarker_path.exists()
        and hand_landmarker_path.exists()
        and object_detector_path.exists()
    )
    if model_valid and assets_present:
        return True

    from scripts.download_assets import download
    from src.ml.training import train_and_save

    if not landmarker_path.exists():
        if status_callback:
            status_callback("Downloading MediaPipe Face Landmarker model...")
        download("landmarker", force=False)

    if not hand_landmarker_path.exists():
        if status_callback:
            status_callback("Downloading MediaPipe Hand Landmarker model...")
        download("hand_landmarker", force=False)

    if not object_detector_path.exists():
        if status_callback:
            status_callback("Downloading MediaPipe Object Detector model (phone detection)...")
        download("object_detector", force=False)

    if not model_valid:
        if not dataset_path.exists():
            if status_callback:
                status_callback("Downloading Mendeley attention dataset V3...")
            download("dataset", force=False)
        if status_callback:
            status_callback("Training multi-modal Random Forest attentiveness pipeline...")
        train_and_save(
            dataset_path,
            model_path=model_path,
            metadata_path=root / "models" / "model_metadata.json",
            metrics_path=root / "reports" / "metrics" / "internal_metrics.json",
        )

    return (
        _model_matches_contract(model_path)
        and landmarker_path.exists()
        and hand_landmarker_path.exists()
        and object_detector_path.exists()
    )
