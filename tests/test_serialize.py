from pathlib import Path

import faiss
import numpy as np

from src.models.hybrid import HybridEffortEstimator
from src.models.serialize import save_hybrid_model
from tests.test_hybrid_unit import FakeRetriever


def test_save_creates_artifacts(tmp_path):
    est = HybridEffortEstimator.__new__(HybridEffortEstimator)
    est.k = 2
    est.model_name = "dummy"
    est.retriever = FakeRetriever()
    est.retriever.fit(["hello world", "other task"], [2.0, 5.0])
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(2)
    index.add(vectors)
    est.retriever.index = index
    est.retriever.dimension = 2
    est.retriever.embeddings = vectors
    est.weights = np.array([0.8, 0.2])
    est.is_trained = True

    out = tmp_path / "hybrid"
    save_hybrid_model(est, out)
    for name in ["meta.json", "weights.npy", "descriptions.joblib", "efforts.npy", "faiss.index"]:
        assert (out / name).exists()
    assert np.allclose(np.load(out / "weights.npy"), est.weights)
