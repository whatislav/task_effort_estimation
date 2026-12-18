"""Модуль тестов serialize, GA, опционального Desharnais-loader и feature store helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.desharnais import load_desharnais
from src.models.ga_optimiser import WeightOptimiser
from src.models.hybrid import HybridEffortEstimator
from src.models.serialize import assert_model_loadable, load_hybrid_model, save_hybrid_model
from tests.test_hybrid_unit import FakeRetriever


def test_desharnais_loader(project_root):
    path = project_root / "data" / "raw" / "desharnais.csv"
    df = load_desharnais(path, create_textual_description=True)
    assert len(df) >= 70
    assert "description" in df.columns
    assert "effort" in df.columns
    assert df["description"].str.contains("=").any()


def test_ga_optimiser_with_fake_retriever():
    retriever = FakeRetriever()
    retriever.fit(["a", "b", "c", "d", "e"], [1, 2, 3, 4, 5])
    opt = WeightOptimiser(retriever, k=3, population_size=8, n_generations=3)
    weights = opt.optimise(["a", "b"], [1.5, 2.5])
    assert len(weights) == 3
    assert np.all(weights >= 0) and np.all(weights <= 1)


def test_hybrid_fit_equal_weights():
    est = HybridEffortEstimator(k=3)
    est.retriever = FakeRetriever()
    est.fit(["t1", "t2", "t3", "t4"], [1.0, 2.0, 3.0, 4.0])
    assert est.is_trained
    assert np.allclose(est.weights, np.ones(3) / 3)


def test_load_hybrid_artifacts(tmp_path, monkeypatch):
    import faiss
    import src.models.serialize as serialize_mod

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

    def patched_init(self, k=5, model_name="all-MiniLM-L6-v2"):
        self.k = k
        self.model_name = model_name
        self.retriever = FakeRetriever()
        self.weights = None
        self.is_trained = False

    monkeypatch.setattr(serialize_mod.HybridEffortEstimator, "__init__", patched_init)
    loaded = load_hybrid_model(out)
    assert loaded.is_trained
    assert np.allclose(loaded.weights, est.weights)

    def retrieve(query, k=2):
        return np.array([0, 1]), np.array([0.9, 0.1], dtype=np.float32)

    loaded.retriever.retrieve = retrieve
    meta = assert_model_loadable(out)
    assert "smoke_prediction" in meta


def test_offline_entity_id_and_online_helpers(monkeypatch):
    from feature_store.offline import entity_id
    from feature_store import online as online_mod

    eid = entity_id("desc", "file.csv", 3.0)
    assert len(eid) == 32

    class FakePipeline:
        def __init__(self, store):
            self.store = store
            self.ops = []

        def set(self, key, value):
            self.ops.append(("set", key, value))
            return self

        def get(self, key):
            self.ops.append(("get", key))
            return self

        def execute(self):
            results = []
            for op in self.ops:
                if op[0] == "set":
                    self.store[op[1]] = op[2]
                    results.append(True)
                else:
                    results.append(self.store.get(op[1]))
            self.ops = []
            return results

    class FakeRedis:
        def __init__(self):
            self.store = {}

        def pipeline(self):
            return FakePipeline(self.store)

        def get(self, key):
            return self.store.get(key)

        def set(self, key, value):
            self.store[key] = value
            return True

    fake = FakeRedis()
    df = pd.DataFrame(
        [
            {
                "entity_id": eid,
                "sprint": 1,
                "text_len": 10,
                "word_count": 2,
                "module_hash": 1,
                "module_effort_mean": 3.0,
                "emb_norm": 1.0,
                "emb_mean": 0.1,
                "domain_tag": "crm",
                "complexity_score": 0.5,
                "effort": 3.0,
                "description": "desc",
            }
        ]
    )
    monkeypatch.setattr(online_mod, "read_offline_features", lambda: df)
    monkeypatch.setattr(online_mod, "get_redis_client", lambda: fake)
    n = online_mod.materialize_online(fake)
    assert n == 1
    got = online_mod.get_online_features(eid, fake)
    assert got is not None
    assert got["effort"] == 3.0
    api = online_mod.OnlineFeatureAPI(fake)
    assert api.get(eid)["domain_tag"] == "crm"
    assert eid in api.mget([eid])
    assert api.refresh() == 1


def test_producer_delivery_and_consumer_writer(tmp_path, monkeypatch, project_root):
    from streaming import producer as producer_mod
    from streaming import consumer as consumer_mod

    # delivery report branches
    class Msg:
        def topic(self):
            return "stories.raw"

        def partition(self):
            return 0

        def offset(self):
            return 1

    producer_mod._delivery_report(None, Msg())
    producer_mod._delivery_report(Exception("boom"), Msg())

    upserted = []

    def fake_upsert(feats, engine=None):
        upserted.append(len(feats))
        return len(feats)

    monkeypatch.setattr(consumer_mod, "upsert_offline_features", fake_upsert)

    payload = {
        "description": "Тест: создать задачу для покрытия",
        "effort": 2.0,
        "module": "Тест",
        "source_file": "Спринт 1.csv",
    }
    out = project_root / "data" / "processed" / "stream_features.csv"
    if out.exists():
        out.unlink()
    consumer_mod.default_writer(payload)
    assert out.exists()
    assert upserted == [1]


def test_etl_extract_raw_frame(project_root):
    from src.etl_pipeline import extract_raw_frame, ensure_schemas

    raw = extract_raw_frame()
    assert len(raw) > 0
    assert "raw_payload" in raw.columns or "payload" in raw.columns or "source_file" in raw.columns


def test_config_dsn():
    from src.utils.config import get_settings

    get_settings.cache_clear()
    s = get_settings()
    assert "postgresql://" in s.postgres_dsn
    assert "psycopg2" in s.sqlalchemy_url
