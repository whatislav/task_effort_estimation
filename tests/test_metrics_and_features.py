import numpy as np
import pandas as pd

from src.features.engineering import build_feature_frame, enrich_with_public_metadata
from src.models.metrics import evaluate


def test_evaluate_perfect():
    y = np.array([1.0, 2.0, 3.0])
    metrics = evaluate(y, y)
    assert metrics["MAE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert metrics["Pred(25)"] == 1.0


def test_evaluate_known_mae():
    y_true = np.array([2.0, 4.0])
    y_pred = np.array([3.0, 6.0])
    metrics = evaluate(y_true, y_pred)
    assert abs(metrics["MAE"] - 1.5) < 1e-9


def test_build_feature_frame(sample_stories):
    df = pd.DataFrame(sample_stories)
    feats = build_feature_frame(df)
    assert "text_len" in feats.columns
    assert "word_count" in feats.columns
    assert "module_hash" in feats.columns
    assert "sprint" in feats.columns
    assert "module_effort_mean" in feats.columns
    enriched = enrich_with_public_metadata(feats)
    assert "domain_tag" in enriched.columns
    assert "complexity_score" in enriched.columns
