"""Модуль сохранения и загрузки артефактов гибридного оценщика."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import joblib
import numpy as np

from .hybrid import HybridEffortEstimator


def save_hybrid_model(estimator: HybridEffortEstimator, directory: str | Path) -> Path:
    """Функция сохранения весов, FAISS-индекса и метаданных гибридной модели."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    meta = {
        "k": estimator.k,
        "model_name": estimator.model_name,
        "is_trained": estimator.is_trained,
        "n_tasks": len(estimator.retriever.task_descriptions or []),
        "dimension": estimator.retriever.dimension,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.save(directory / "weights.npy", estimator.weights)
    joblib.dump(estimator.retriever.task_descriptions, directory / "descriptions.joblib")
    np.save(directory / "efforts.npy", estimator.retriever.task_efforts)
    if estimator.retriever.index is not None:
        faiss.write_index(estimator.retriever.index, str(directory / "faiss.index"))
    if estimator.retriever.embeddings is not None:
        np.save(directory / "embeddings.npy", estimator.retriever.embeddings)
    return directory


def load_hybrid_model(directory: str | Path) -> HybridEffortEstimator:
    """Функция загрузки гибридной модели из каталога артефактов."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    estimator = HybridEffortEstimator(k=meta["k"], model_name=meta["model_name"])
    estimator.weights = np.load(directory / "weights.npy")
    estimator.retriever.task_descriptions = joblib.load(directory / "descriptions.joblib")
    estimator.retriever.task_efforts = np.load(directory / "efforts.npy")
    estimator.retriever.dimension = meta["dimension"]
    estimator.retriever.index = faiss.read_index(str(directory / "faiss.index"))
    emb_path = directory / "embeddings.npy"
    if emb_path.exists():
        estimator.retriever.embeddings = np.load(emb_path)
    estimator.is_trained = True
    return estimator


def assert_model_loadable(directory: str | Path) -> dict:
    """Функция проверки загрузки артефактов и выполнения smoke-прогноза."""
    directory = Path(directory)
    required = ["meta.json", "weights.npy", "descriptions.joblib", "efforts.npy", "faiss.index"]
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts: {missing}")
    estimator = load_hybrid_model(directory)
    sample = estimator.retriever.task_descriptions[0]
    pred = estimator.predict(sample)
    if not np.isfinite(pred):
        raise ValueError("Loaded model produced non-finite prediction")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    meta["smoke_prediction"] = float(pred)
    return meta
