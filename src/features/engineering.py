"""Модуль инженерии признаков для очищенных историй и матриц эмбеддингов."""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.data.splits import extract_sprint_number


def _module_hash(module: str) -> int:
    digest = hashlib.md5(str(module).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10_000


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Функция построения табличных признаков для слоёв Features и Enriched.

    Ожидаемые колонки: description, effort, опционально module, source_file.
    """
    out = df.copy()
    if "module" not in out.columns:
        out["module"] = out["description"].str.split(":", n=1).str[0].fillna("")
    if "source_file" not in out.columns:
        out["source_file"] = ""

    out["sprint"] = out["source_file"].map(extract_sprint_number)
    out["text_len"] = out["description"].astype(str).str.len()
    out["word_count"] = out["description"].astype(str).str.split().str.len()
    out["module_hash"] = out["module"].map(_module_hash)
    out["has_colon"] = out["description"].astype(str).str.contains(":").astype(int)

    # Historical effort stats by module (leak-safe only if computed on train later;
    # here we store global stats for feature-store demos / offline enrichment).
    module_stats = out.groupby("module")["effort"].agg(["mean", "std", "count"])
    module_stats = module_stats.rename(
        columns={"mean": "module_effort_mean", "std": "module_effort_std", "count": "module_count"}
    )
    out = out.merge(module_stats, left_on="module", right_index=True, how="left")
    out["module_effort_std"] = out["module_effort_std"].fillna(0.0)

    # Embedding summary placeholders filled later by encode_descriptions
    out["emb_norm"] = np.nan
    out["emb_mean"] = np.nan
    return out


def encode_descriptions(
    texts,
    model_name: str = "all-MiniLM-L6-v2",
    model: SentenceTransformer | None = None,
) -> np.ndarray:
    """Функция кодирования текстов эмбеддингами Sentence-BERT."""
    encoder = model or SentenceTransformer(model_name)
    vectors = encoder.encode(list(texts), show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def attach_embedding_summaries(feature_df: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """Функция добавления сводных статистик эмбеддингов к таблице признаков."""
    out = feature_df.copy()
    out["emb_norm"] = np.linalg.norm(embeddings, axis=1)
    out["emb_mean"] = embeddings.mean(axis=1)
    out["emb_std"] = embeddings.std(axis=1)
    out["emb_max"] = embeddings.max(axis=1)
    out["emb_min"] = embeddings.min(axis=1)
    return out


def enrich_with_public_metadata(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Функция локального обогащения: доменные теги и эвристика сложности по тексту.

    ``complexity_score`` считается только из длины/числа слов (без target ``effort``),
    чтобы не подмешивать ответ в признак на этапе enrichment.
    """
    out = feature_df.copy()
    domain_keywords = {
        "crm": ["контакт", "контрагент", "запрос", "сделк", "клиент"],
        "tasks": ["задач", "спринт", "канбан"],
        "search": ["поиск", "фильтр", "сортир"],
        "auth": ["авторизац", "логин", "роль", "доступ"],
        "ui": ["интерфейс", "экран", "форм", "список"],
    }

    def detect_domain(text: str) -> str:
        low = str(text).lower()
        for domain, words in domain_keywords.items():
            if any(w in low for w in words):
                return domain
        return "general"

    out["domain_tag"] = out["description"].map(detect_domain)
    out["complexity_score"] = (
        0.55 * np.log1p(out["text_len"].astype(float))
        + 0.45 * np.log1p(out["word_count"].astype(float))
    )
    return out
