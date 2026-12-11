import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_COLUMNS, build_features
from src.models import MODELS_DIR, load_model
from src.preprocessing import load_clean_matches

pytestmark = pytest.mark.skipif(not (MODELS_DIR / "best_model.joblib").exists(),
                                reason="run scripts/run_pipeline.py first")


@pytest.fixture(scope="module")
def saved():
    return load_model()


def test_metadata_is_complete(saved):
    _, meta = saved
    for key in ["model", "saved_at", "features", "test_metrics", "train_period", "test_period", "seed"]:
        assert key in meta
    assert meta["features"] == FEATURE_COLUMNS
    assert set(meta["classes"]) == {"H", "D", "A"}
    assert meta["train_period"][1] < meta["test_period"][0]


def test_model_predicts_valid_probabilities(saved):
    pipeline, _ = saved
    matches = load_clean_matches()
    recent = build_features(matches).tail(200)
    proba = pipeline.predict_proba(recent[FEATURE_COLUMNS])
    assert proba.shape == (200, 3)
    assert np.allclose(proba.sum(axis=1), 1)
    assert set(pipeline.predict(recent[FEATURE_COLUMNS])) <= {"H", "D", "A"}


def test_model_handles_missing_history(saved):
    pipeline, _ = saved
    row = pd.DataFrame([{c: np.nan for c in FEATURE_COLUMNS}])
    row["neutral"], row["home_is_host"], row["away_is_host"] = True, False, False
    row["tournament_category"] = "unknown_category"
    proba = pipeline.predict_proba(row[FEATURE_COLUMNS])
    assert np.isfinite(proba).all()


def test_model_beats_naive_baseline(saved):
    _, meta = saved
    assert meta["test_metrics"]["log_loss"] < 1.0
    assert meta["test_metrics"]["accuracy"] > 0.5
