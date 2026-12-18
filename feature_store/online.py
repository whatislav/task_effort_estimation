"""Модуль онлайн-хранилища признаков (Feature Store) на Redis."""

from __future__ import annotations

import json
from typing import Any

import redis

from src.utils.config import get_settings
from feature_store.offline import read_offline_features


FEATURE_KEYS = [
    "sprint",
    "text_len",
    "word_count",
    "module_hash",
    "module_effort_mean",
    "emb_norm",
    "emb_mean",
    "domain_tag",
    "complexity_score",
    "effort",
]


def get_redis_client() -> redis.Redis:
    settings = get_settings()
    return redis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        decode_responses=True,
    )


def _key(entity_id: str) -> str:
    return f"fs:story:{entity_id}"


def materialize_online(client: redis.Redis | None = None) -> int:
    """Функция копирования строк офлайн-признаков в хэши и JSON Redis."""
    client = client or get_redis_client()
    df = read_offline_features()
    pipe = client.pipeline()
    for _, row in df.iterrows():
        payload = {k: row[k] for k in FEATURE_KEYS if k in row and pd_notna(row[k])}
        payload["description"] = row.get("description", "")
        # Convert numpy / non-JSON types
        serializable = {
            k: (float(v) if isinstance(v, (int, float)) and k != "domain_tag" else v)
            for k, v in payload.items()
        }
        if "domain_tag" in payload:
            serializable["domain_tag"] = str(payload["domain_tag"])
        if "sprint" in payload and payload["sprint"] is not None:
            serializable["sprint"] = int(payload["sprint"])
        if "module_hash" in payload and payload["module_hash"] is not None:
            serializable["module_hash"] = int(payload["module_hash"])
        pipe.set(_key(row["entity_id"]), json.dumps(serializable, ensure_ascii=False))
    pipe.execute()
    return len(df)


def pd_notna(value: Any) -> bool:
    if value is None:
        return False
    try:
        import pandas as pd

        return not pd.isna(value)
    except Exception:
        return True


def get_online_features(entity_id: str, client: redis.Redis | None = None) -> dict[str, Any] | None:
    client = client or get_redis_client()
    raw = client.get(_key(entity_id))
    if raw is None:
        return None
    return json.loads(raw)


def get_online_features_batch(
    entity_ids: list[str], client: redis.Redis | None = None
) -> dict[str, dict[str, Any]]:
    client = client or get_redis_client()
    pipe = client.pipeline()
    for eid in entity_ids:
        pipe.get(_key(eid))
    values = pipe.execute()
    out: dict[str, dict[str, Any]] = {}
    for eid, raw in zip(entity_ids, values):
        if raw is not None:
            out[eid] = json.loads(raw)
    return out


class OnlineFeatureAPI:
    """Класс небольшого Python API над онлайн-хранилищем признаков."""

    def __init__(self, client: redis.Redis | None = None):
        """Метод создания API-обёртки над клиентом Redis."""
        self.client = client or get_redis_client()

    def get(self, entity_id: str) -> dict[str, Any] | None:
        """Метод чтения признаков одной сущности."""
        return get_online_features(entity_id, self.client)

    def mget(self, entity_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Метод чтения признаков набора сущностей."""
        return get_online_features_batch(entity_ids, self.client)

    def refresh(self) -> int:
        """Метод перематериализации онлайн-признаков из офлайн-слоя."""
        return materialize_online(self.client)


if __name__ == "__main__":
    n = materialize_online()
    print(f"Online feature store keys written: {n}")
