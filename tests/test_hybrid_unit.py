"""Модуль юнит-тестов гибридного оценщика с компактным fake-retriever (без загрузки SBERT)."""

import numpy as np

from src.models.hybrid import HybridEffortEstimator
from src.models.metrics import evaluate


class FakeRetriever:
    def __init__(self):
        self.task_descriptions = ["a", "b", "c", "d", "e"]
        self.task_efforts = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        self.dimension = 4
        self.embeddings = None
        self.index = None
        self.model_name = "fake"

    def fit(self, descriptions, efforts):
        self.task_descriptions = list(descriptions)
        self.task_efforts = np.array(efforts, dtype=np.float32)
        return self

    def retrieve(self, query, k=5):
        k = min(k, len(self.task_efforts))
        indices = np.arange(k)
        sims = np.linspace(1.0, 0.5, k)
        return indices, sims


def test_hybrid_equal_weights_predict():
    est = HybridEffortEstimator(k=3)
    est.retriever = FakeRetriever()
    est.retriever.fit(["t1", "t2", "t3"], [2.0, 4.0, 6.0])
    est.weights = np.ones(3) / 3
    est.is_trained = True
    pred = est.predict("anything")
    assert np.isfinite(pred)
    assert pred > 0


def test_predict_with_neighbors():
    est = HybridEffortEstimator(k=2)
    est.retriever = FakeRetriever()
    est.retriever.fit(["alpha", "beta"], [3.0, 5.0])
    est.weights = np.array([0.7, 0.3])
    est.is_trained = True
    out = est.predict_with_neighbors("q")
    assert "predicted_effort" in out
    assert len(out["neighbors"]) == 2


def test_batch_and_metrics():
    est = HybridEffortEstimator(k=2)
    est.retriever = FakeRetriever()
    est.retriever.fit(["a", "b"], [2.0, 4.0])
    est.weights = np.ones(2) / 2
    est.is_trained = True
    preds = est.predict_batch(["q1", "q2"])
    metrics = evaluate([2.0, 4.0], preds)
    assert "MAE" in metrics
