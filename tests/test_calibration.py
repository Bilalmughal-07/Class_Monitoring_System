import pandas as pd

from src.ml.calibrate import calibrate_thresholds


def test_calibration_uses_validation_labels_and_reports_coverage():
    records = pd.DataFrame(
        {
            "attentive_probability": [0.95, 0.90, 0.10, 0.05, 0.52, 0.48],
            "quality_score": [0.9, 0.8, 0.9, 0.8, 0.9, 0.9],
            "label": [0, 0, 1, 1, 0, 1],
        }
    )
    result = calibrate_thresholds(records)
    assert 0.50 <= result.confidence_threshold <= 0.90
    assert 0.80 <= result.coverage <= 1
    assert result.accepted_count <= result.total_count
