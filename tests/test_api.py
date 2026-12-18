"""Модуль интеграционных тестов API для эндпоинтов health и predict."""

from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

import api.main as api_main
import api.model_loader as model_loader


def _fake_model():
    """Функция создания компактного in-memory оценщика без загрузки эмбеддингов."""
    descriptions = ["alpha", "beta"]
    efforts = np.array([3.0, 5.0], dtype=np.float32)
    weights = np.array([0.6, 0.4])

    def predict_with_neighbors(query: str, k: int | None = None):
        k = k or 2
        indices = np.arange(min(k, len(efforts)))
        similarities = np.linspace(1.0, 0.5, len(indices))
        neighbors = [
            {
                "description": descriptions[int(i)],
                "effort": float(efforts[int(i)]),
                "similarity": float(sim),
            }
            for i, sim in zip(indices, similarities)
        ]
        prediction = float(np.average(efforts[indices], weights=weights[: len(indices)]))
        return {"predicted_effort": prediction, "neighbors": neighbors}

    return SimpleNamespace(predict_with_neighbors=predict_with_neighbors)


def test_health_and_predict(monkeypatch):
    """Функция проверки готовности health и валидации с оценкой текста в predict."""
    model_loader.clear_model_cache()
    monkeypatch.setattr(api_main, "get_model", _fake_model)
    monkeypatch.setattr(model_loader, "get_model", _fake_model)
    monkeypatch.setattr(api_main, "is_model_ready", lambda: True)
    client = TestClient(api_main.app)

    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] in {"ok", "degraded"}

    bad = client.post("/predict", json={"description": "ab"})
    assert bad.status_code == 422

    ok = client.post("/predict", json={"description": "Создать контакт в CRM системе"})
    assert ok.status_code == 200
    data = ok.json()
    assert "predicted_effort" in data
    assert "neighbors" in data
    assert data["latency_ms"] >= 0
