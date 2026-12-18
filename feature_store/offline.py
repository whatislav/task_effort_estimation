"""Модуль офлайн-хранилища признаков (Feature Store) на PostgreSQL."""

from __future__ import annotations

import hashlib

import pandas as pd
from sqlalchemy import create_engine, text

from src.etl_pipeline import ensure_schemas, get_engine, run_etl_to_csv_only
from src.utils.config import PROJECT_ROOT


def entity_id(description: str, source_file: str, effort: float) -> str:
    """Функция построения стабильного идентификатора сущности по описанию, файлу и effort."""
    raw = f"{description}:{source_file}:{effort}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def materialize_offline(engine=None) -> int:
    """Функция загрузки признаков в таблицу feature_store.story_offline."""
    engine = engine or get_engine()
    ensure_schemas(engine)
    cleaned, features = run_etl_to_csv_only()
    _ = cleaned

    rows = features.copy()
    rows["entity_id"] = [
        entity_id(d, s, e)
        for d, s, e in zip(rows["description"], rows["source_file"], rows["effort"])
    ]
    cols = [
        "entity_id",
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
        "description",
    ]
    frame = rows[cols]

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE feature_store.story_offline"))
    frame.to_sql(
        "story_offline",
        engine,
        schema="feature_store",
        if_exists="append",
        index=False,
        method="multi",
    )

    # Also run SQL backfill script for idempotency demo
    sql = (PROJECT_ROOT / "sql" / "queries.sql").read_text(encoding="utf-8")
    insert_sql = sql.split("-- Target balance")[0]
    with engine.begin() as conn:
        conn.execute(text(insert_sql))

    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM feature_store.story_offline")).scalar()
    return int(count)


def read_offline_features(entity_ids: list[str] | None = None, engine=None) -> pd.DataFrame:
    """Функция чтения признаков из офлайн-хранилища (все или по списку id)."""
    engine = engine or get_engine()
    if entity_ids:
        placeholders = ", ".join([f":id{i}" for i in range(len(entity_ids))])
        query = text(
            f"SELECT * FROM feature_store.story_offline WHERE entity_id IN ({placeholders})"
        )
        params = {f"id{i}": eid for i, eid in enumerate(entity_ids)}
        return pd.read_sql(query, engine, params=params)
    return pd.read_sql("SELECT * FROM feature_store.story_offline", engine)


_UPSERT_OFFLINE_SQL = text(
    """
    INSERT INTO feature_store.story_offline (
        entity_id, sprint, text_len, word_count, module_hash,
        module_effort_mean, emb_norm, emb_mean, domain_tag,
        complexity_score, effort, description, updated_at
    ) VALUES (
        :entity_id, :sprint, :text_len, :word_count, :module_hash,
        :module_effort_mean, :emb_norm, :emb_mean, :domain_tag,
        :complexity_score, :effort, :description, NOW()
    )
    ON CONFLICT (entity_id) DO UPDATE SET
        sprint = EXCLUDED.sprint,
        text_len = EXCLUDED.text_len,
        word_count = EXCLUDED.word_count,
        module_hash = EXCLUDED.module_hash,
        module_effort_mean = EXCLUDED.module_effort_mean,
        emb_norm = EXCLUDED.emb_norm,
        emb_mean = EXCLUDED.emb_mean,
        domain_tag = EXCLUDED.domain_tag,
        complexity_score = EXCLUDED.complexity_score,
        effort = EXCLUDED.effort,
        description = EXCLUDED.description,
        updated_at = NOW()
    """
)


def _scalar_or_none(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def upsert_offline_features(features: pd.DataFrame, engine=None) -> int:
    """Функция upsert строк признаков в ``feature_store.story_offline``.

    Используется потоковым consumer'ом: одна или несколько строк за вызов.
    """
    if features.empty:
        return 0

    engine = engine or get_engine()
    ensure_schemas(engine)

    rows = features.copy()
    if "entity_id" not in rows.columns:
        rows["entity_id"] = [
            entity_id(str(d), str(s), float(e))
            for d, s, e in zip(rows["description"], rows["source_file"], rows["effort"])
        ]

    cols = [
        "entity_id",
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
        "description",
    ]
    for col in cols:
        if col not in rows.columns:
            rows[col] = None

    payloads = []
    for _, row in rows.iterrows():
        payloads.append({col: _scalar_or_none(row[col]) for col in cols})

    with engine.begin() as conn:
        for payload in payloads:
            conn.execute(_UPSERT_OFFLINE_SQL, payload)
    return len(payloads)


if __name__ == "__main__":
    n = materialize_offline()
    print(f"Offline feature store rows: {n}")
