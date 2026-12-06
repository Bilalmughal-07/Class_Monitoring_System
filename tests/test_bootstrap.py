from pathlib import Path
from types import SimpleNamespace

import joblib
import pytest

from src.analytics.aggregator import aggregate_predictions
from src.bootstrap import _model_matches_contract
from src.config import load_settings
from src.data.feature_contract import FEATURE_NAMES, MODEL_FEATURE_NAMES
from src.ml.predict import classify_probability, prediction_record


def test_settings_load_and_privacy_defaults():
    settings = load_settings()
    assert settings.privacy.recognition_enabled is False
    assert settings.privacy.persist_identity is False


def test_uncertain_is_not_counted_as_inattentive():
    result = aggregate_predictions(
        [{"prediction": "Attentive"}, {"prediction": "Inattentive"}, {"prediction": "Uncertain"}]
    )
    assert result.valid_predictions == 2
    assert result.attentive_rate == 50
    assert result.inattentive_rate == 50
    assert result.coverage == pytest.approx((2 / 3) * 100)


def test_low_confidence_is_uncertain():
    assert classify_probability(0.55, quality_score=1.0) == "Uncertain"
    assert classify_probability(0.90, quality_score=1.0) == "Attentive"
    assert classify_probability(0.10, quality_score=1.0) == "Inattentive"


def test_prediction_record_is_anonymous_and_stable():
    record = prediction_record(
        timestamp_ms=1000,
        window_id=2,
        temporary_face_index=0,
        attentive_probability=0.8,
        quality_score=0.9,
        confidence_threshold=0.6,
        min_quality_score=0.5,
    )
    assert set(record) == {
        "timestamp_ms",
        "window_id",
        "temporary_face_index",
        "attentive_probability",
        "inattentive_probability",
        "quality_score",
        "prediction",
        "accepted_for_aggregation",
    }
    assert "name" not in record
    assert record["prediction"] == "Attentive"


def test_bootstrap_accepts_only_the_classifier_feature_schema(tmp_path: Path):
    model_path = tmp_path / "model.joblib"
    joblib.dump(SimpleNamespace(feature_names_in_=MODEL_FEATURE_NAMES), model_path)
    assert _model_matches_contract(model_path)

    joblib.dump(SimpleNamespace(feature_names_in_=FEATURE_NAMES), model_path)
    assert not _model_matches_contract(model_path)
