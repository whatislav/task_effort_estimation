"""Модуль продюсера Kafka для публикации очищенных историй с retry и асинхронной доставкой."""

from __future__ import annotations

import json
import os
import time
from typing import Iterable

import pandas as pd
from confluent_kafka import Producer
from sqlalchemy import text

from src.etl_pipeline import get_engine, run_etl_to_csv_only
from src.utils.config import get_settings


def _delivery_report(err, msg):
    if err is not None:
        print(f"Delivery failed: {err}")
    else:
        print(f"Delivered to {msg.topic()} [{msg.partition()}] @ {msg.offset()}")


def build_producer(bootstrap: str | None = None) -> Producer:
    """Функция создания Kafka-продюсера с retries и идемпотентной доставкой."""
    settings = get_settings()
    conf = {
        "bootstrap.servers": bootstrap or settings.kafka_bootstrap,
        "acks": "all",
        "retries": 5,
        "linger.ms": 20,
        "enable.idempotence": True,
    }
    return Producer(conf)


def route_raw_topic(module: str) -> str:
    """Функция выбора входного топика (сейчас единый raw; ключ/заголовки несут маршрут)."""
    settings = get_settings()
    _ = module
    return settings.kafka_topic


def load_stories_from_postgres(limit: int | None = None, engine=None) -> pd.DataFrame:
    """Функция чтения очищенных историй из PostgreSQL (слой cleaned)."""
    engine = engine or get_engine()
    sql = """
        SELECT id, description, effort, COALESCE(module, '') AS module,
               COALESCE(source_file, '') AS source_file
        FROM cleaned.user_stories
        ORDER BY id
    """
    if limit is not None:
        sql += f" LIMIT {int(limit)}"
    return pd.read_sql(text(sql), engine)


def iter_story_messages(limit: int | None = None) -> Iterable[dict]:
    """Функция итерации сообщений: сначала Postgres cleaned, иначе CSV-ETL."""
    source = "postgres"
    try:
        rows = load_stories_from_postgres(limit=limit)
        if rows.empty:
            raise RuntimeError("cleaned.user_stories is empty")
    except Exception as exc:  # noqa: BLE001
        print(f"Postgres source unavailable ({exc}); falling back to CSV ETL")
        cleaned, _ = run_etl_to_csv_only()
        rows = cleaned if limit is None else cleaned.head(limit)
        source = "csv"

    for idx, row in rows.iterrows():
        event_key = row["id"] if "id" in rows.columns and pd.notna(row.get("id")) else idx
        module = row.get("module", "") or ""
        yield {
            "event_id": f"story-{event_key}",
            "description": row["description"],
            "effort": float(row["effort"]),
            "module": module,
            "source_file": row.get("source_file", "") or "",
            "source": source,
            "route": "raw",
        }


def publish_stories(limit: int | None = 20, flush_timeout: float = 10.0) -> int:
    """Функция асинхронной публикации историй в топик ``stories.raw``."""
    settings = get_settings()
    producer = build_producer()
    count = 0
    for payload in iter_story_messages(limit=limit):
        topic = route_raw_topic(payload["module"])
        headers = [
            ("event_id", payload["event_id"].encode("utf-8")),
            ("route", b"raw"),
            ("module", str(payload["module"]).encode("utf-8")),
            ("source", str(payload["source"]).encode("utf-8")),
        ]
        producer.produce(
            topic,
            key=payload["event_id"].encode("utf-8"),
            value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            callback=_delivery_report,
        )
        producer.poll(0)
        count += 1
        time.sleep(0.01)
    producer.flush(flush_timeout)
    return count


if __name__ == "__main__":
    env_limit = os.getenv("STREAM_LIMIT", "20").strip()
    limit = None if env_limit in {"", "0", "none", "None"} else int(env_limit)
    n = publish_stories(limit=limit)
    print(f"Published {n} messages to {get_settings().kafka_topic}")
