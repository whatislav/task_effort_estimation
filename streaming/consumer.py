"""Модуль группы потребителей Kafka для записи признаков в хранилище.

Смещение (offset) фиксируется только после успешной записи в PostgreSQL
Feature Store (семантика at-least-once в рамках задания).

Маршрутизация:
- успешная обработка → топик ``stories.features``;
- ошибка записи → топик ``stories.dlq``, затем commit (без зацикливания poison pill).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import traceback
from typing import Callable

from confluent_kafka import Consumer, KafkaException, Producer

from feature_store.offline import upsert_offline_features
from src.features.engineering import build_feature_frame, enrich_with_public_metadata
from src.utils.config import PROJECT_ROOT, get_settings
from streaming.producer import build_producer

_RUNNING = True


def _handle_signal(signum, frame):  # noqa: ARG001
    global _RUNNING
    _RUNNING = False


def build_consumer(bootstrap: str | None = None, group: str | None = None) -> Consumer:
    """Функция создания Kafka-консьюмера с ручным commit и consumer group."""
    settings = get_settings()
    conf = {
        "bootstrap.servers": bootstrap or settings.kafka_bootstrap,
        "group.id": group or settings.kafka_group,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    }
    return Consumer(conf)


def _features_from_payload(payload: dict):
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "description": payload["description"],
                "effort": payload["effort"],
                "module": payload.get("module", ""),
                "source_file": payload.get("source_file", ""),
            }
        ]
    )
    return enrich_with_public_metadata(build_feature_frame(df))


def _produce_json(
    producer: Producer,
    topic: str,
    key: str,
    payload: dict,
    route: str,
) -> None:
    headers = [
        ("event_id", key.encode("utf-8")),
        ("route", route.encode("utf-8")),
    ]
    producer.produce(
        topic,
        key=key.encode("utf-8"),
        value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
    )
    producer.poll(0)


def default_writer(
    payload: dict,
    router: Producer | None = None,
) -> None:
    """Функция записи события в PostgreSQL Feature Store и маршрутизации результата.

    Основное хранилище — ``feature_store.story_offline`` (upsert).
    CSV ``data/processed/stream_features.csv`` — локальный audit-лог демо.
    При успехе публикует ack в ``stories.features``; при ошибке — в ``stories.dlq``.
    """
    settings = get_settings()
    event_id = str(payload.get("event_id", "unknown"))
    producer = router

    try:
        from feature_store.offline import entity_id as make_eid

        feats = _features_from_payload(payload)
        eid = make_eid(
            str(payload["description"]),
            str(payload.get("source_file", "")),
            float(payload["effort"]),
        )
        feats["entity_id"] = eid
        upsert_offline_features(feats)

        out = PROJECT_ROOT / "data" / "processed" / "stream_features.csv"
        header = not out.exists()
        feats.to_csv(out, mode="a", header=header, index=False, encoding="utf-8")

        if producer is not None:
            row = feats.iloc[0]
            text_len = row["text_len"] if "text_len" in row else None
            ack = {
                "event_id": event_id,
                "route": "features",
                "entity_id": eid,
                "effort": float(payload["effort"]),
                "module": payload.get("module", ""),
                "text_len": int(text_len) if text_len == text_len else None,
                "domain_tag": str(row.get("domain_tag", "")),
            }
            _produce_json(producer, settings.kafka_topic_features, event_id, ack, "features")
    except Exception as exc:  # noqa: BLE001
        if producer is not None:
            dead = {
                "event_id": event_id,
                "route": "dlq",
                "error": str(exc),
                "traceback": traceback.format_exc()[-2000:],
                "payload": payload,
            }
            _produce_json(producer, settings.kafka_topic_dlq, event_id, dead, "dlq")
            producer.flush(5)
        raise


def consume_loop(
    max_messages: int | None = None,
    writer: Callable[..., None] = default_writer,
    poll_timeout: float = 1.0,
):
    """Функция цикла чтения ``stories.raw`` с commit после записи в хранилище."""
    settings = get_settings()
    consumer = build_consumer()
    router = build_producer()
    consumer.subscribe([settings.kafka_topic])
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    processed = 0
    try:
        while _RUNNING and (max_messages is None or processed < max_messages):
            msg = consumer.poll(poll_timeout)
            if msg is None:
                continue
            if msg.error():
                raise KafkaException(msg.error())
            payload = json.loads(msg.value().decode("utf-8"))
            try:
                writer(payload, router=router)
            except TypeError:
                # tests may pass a writer(payload) without router kw
                writer(payload)
            except Exception as exc:  # noqa: BLE001
                # DLQ already published inside default_writer; commit to avoid poison loop
                print(f"Failed event {payload.get('event_id')}: {exc}")
                consumer.commit(asynchronous=False)
                processed += 1
                continue

            consumer.commit(asynchronous=False)
            router.flush(2)
            processed += 1
            print(f"Processed event {payload.get('event_id')} ({processed})")
    finally:
        try:
            router.flush(5)
        except Exception:  # noqa: BLE001
            pass
        consumer.close()
    return processed


if __name__ == "__main__":
    raw = os.getenv("STREAM_MAX_MESSAGES", "").strip()
    if len(sys.argv) > 1:
        limit: int | None = int(sys.argv[1])
    elif raw in {"", "0", "none", "None"}:
        limit = None
    else:
        limit = int(raw)
    n = consume_loop(max_messages=limit)
    print(f"Consumed {n} messages")
