"""Automatic asset downloading and model bootstrapping for cloud deployment."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)


def ensure_system_assets(
    root: Path | None = None,
    *,
    status_callback: Callable[[str], None] | None = None,
) -> bool:
    """Ensure face_landmarker.task and attentiveness_pipeline.joblib exist.

    Downloads the official MediaPipe landmarker and Mendeley dataset, and trains
    the pipeline if either asset is missing.
    """
    if root is None:
        root = Path(__file__).resolve().parents[1]

    model_path = root / "models" / "attentiveness_pipeline.joblib"
    landmarker_path = root / "models" / "face_landmarker.task"
    dataset_path = root / "data" / "external" / "attention_detection_dataset_v3.csv"

    if model_path.exists() and landmarker_path.exists():
        return True

    from scripts.download_assets import download
    from src.ml.training import train_and_save

    if not landmarker_path.exists():
        if status_callback:
            status_callback("Downloading MediaPipe Face Landmarker model...")
        download("landmarker", force=False)

    if not model_path.exists():
        if not dataset_path.exists():
            if status_callback:
                status_callback("Downloading Mendeley attention dataset V3...")
            download("dataset", force=False)
        if status_callback:
            status_callback("Training initial Random Forest attentiveness pipeline...")
        train_and_save(
            dataset_path,
            model_path=model_path,
            metadata_path=root / "models" / "model_metadata.json",
            metrics_path=root / "reports" / "metrics" / "internal_metrics.json",
        )

    return model_path.exists() and landmarker_path.exists()
