"""Модуль ETL-конвейера: CSV в слои PostgreSQL raw/cleaned/features/enriched."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from src.data.parse_real_company import merge_real_company_csvs
from src.features.engineering import (
    attach_embedding_summaries,
    build_feature_frame,
    encode_descriptions,
    enrich_with_public_metadata,
)
from src.utils.config import PROJECT_ROOT, get_settings


RAW_DIR = PROJECT_ROOT / "data" / "raw" / "real_company_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def get_engine(url: str | None = None):
    settings = get_settings()
    return create_engine(url or settings.sqlalchemy_url)


def load_sql_file(engine, path: Path):
    sql = path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        # Split on semicolons carefully enough for our simple DDL scripts
        for stmt in sql.split(";"):
            chunk = stmt.strip()
            if chunk:
                conn.execute(text(chunk))


def ensure_schemas(engine):
    sql_dir = PROJECT_ROOT / "sql"
    load_sql_file(engine, sql_dir / "schema.sql")
    load_sql_file(engine, sql_dir / "layers.sql")


def extract_raw_frame() -> pd.DataFrame:
    """Функция загрузки сырых sprint-файлов в staging DataFrame (одна строка на исходную запись)."""
    frames = []
    for path in sorted(RAW_DIR.glob("*.csv")):
        df = pd.read_csv(path, encoding="utf-8")
        df["source_file"] = path.name
        df["payload"] = df.apply(lambda r: r.dropna().to_dict(), axis=1)
        frames.append(df[["source_file", "payload"]])
    if not frames:
        raise FileNotFoundError(f"No CSV files in {RAW_DIR}")
    out = pd.concat(frames, ignore_index=True)
    out["payload"] = out["payload"].map(lambda d: json.dumps(d, ensure_ascii=False))
    return out


def build_cleaned_frame() -> pd.DataFrame:
    cleaned = merge_real_company_csvs(
        RAW_DIR,
        save_path=PROCESSED_DIR / "real_company_prepared.csv",
        effort_column="Sum - Story Points",
        module_col=0,
        text_col=1,
        header="auto",
    )
    # Drop duplicates by description+effort+source while keeping first
    cleaned = cleaned.drop_duplicates(
        subset=["description", "effort", "source_file"], keep="first"
    ).reset_index(drop=True)
    # Remove extreme outliers: effort below 0.5 already filtered; clip top if needed
    q99 = cleaned["effort"].quantile(0.99)
    cleaned = cleaned[cleaned["effort"] <= max(q99, 13)].reset_index(drop=True)
    cleaned.to_csv(PROCESSED_DIR / "cleaned_stories.csv", index=False, encoding="utf-8")
    return cleaned


def build_features_frame(cleaned: pd.DataFrame, model_name: str | None = None) -> pd.DataFrame:
    settings = get_settings()
    model_name = model_name or settings.embedding_model
    features = build_feature_frame(cleaned)
    embeddings = encode_descriptions(features["description"], model_name=model_name)
    features = attach_embedding_summaries(features, embeddings)
    features = enrich_with_public_metadata(features)

    # Persist embedding matrix separately for ML notebooks
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    emb_path = PROCESSED_DIR / "embeddings.npy"
    import numpy as np

    np.save(emb_path, embeddings)
    features.to_csv(PROCESSED_DIR / "features.csv", index=False, encoding="utf-8")
    return features


def write_layers_to_postgres(engine=None):
    engine = engine or get_engine()
    ensure_schemas(engine)

    raw = extract_raw_frame()
    cleaned = build_cleaned_frame()
    features = build_features_frame(cleaned)

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE raw.user_stories RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE cleaned.user_stories RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE features.story_features RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE enriched.story_enriched RESTART IDENTITY CASCADE"))

    raw_df = raw.rename(columns={"payload": "raw_payload"})
    raw_df.to_sql(
        "user_stories",
        engine,
        schema="raw",
        if_exists="append",
        index=False,
        method="multi",
    )

    cleaned_out = cleaned.copy()
    cleaned_out.to_sql(
        "user_stories",
        engine,
        schema="cleaned",
        if_exists="append",
        index=False,
        method="multi",
    )

    feature_cols = [
        "description",
        "effort",
        "module",
        "source_file",
        "sprint",
        "text_len",
        "word_count",
        "module_hash",
        "has_colon",
        "module_effort_mean",
        "module_effort_std",
        "module_count",
        "emb_norm",
        "emb_mean",
        "emb_std",
        "emb_max",
        "emb_min",
    ]
    features[feature_cols].to_sql(
        "story_features",
        engine,
        schema="features",
        if_exists="append",
        index=False,
        method="multi",
    )

    enriched_cols = feature_cols + ["domain_tag", "complexity_score"]
    features[enriched_cols].to_sql(
        "story_enriched",
        engine,
        schema="enriched",
        if_exists="append",
        index=False,
        method="multi",
    )

    return {
        "raw_rows": len(raw_df),
        "cleaned_rows": len(cleaned),
        "features_rows": len(features),
    }


def run_etl_to_csv_only():
    """Функция офлайн-ETL без PostgreSQL для ноутбуков и тестов."""
    cleaned = build_cleaned_frame()
    features = build_features_frame(cleaned)
    return cleaned, features


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run effort estimation ETL")
    parser.add_argument("--postgres", action="store_true", help="Write layers to PostgreSQL")
    args = parser.parse_args()
    if args.postgres:
        stats = write_layers_to_postgres()
        print(stats)
    else:
        cleaned, features = run_etl_to_csv_only()
        print(f"cleaned={len(cleaned)} features={len(features)}")
