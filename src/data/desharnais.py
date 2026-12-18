"""Модуль опциональной загрузки публичного датасета Desharnais.

Не используется в основном CRM-пайплайне (ETL / train / API / Kafka).
Оставлен для сравнений и unit-тестов загрузчика.
"""

from pathlib import Path

import pandas as pd


def load_desharnais(file_path, create_textual_description=True, save_path=None):
    """Функция загрузки Desharnais и при необходимости синтеза текстовых описаний."""
    df = pd.read_csv(file_path, sep=None, engine="python")
    target_col = "Effort"
    if target_col not in df.columns:
        raise KeyError(f"Column '{target_col}' not found. Available: {list(df.columns)}")

    df = df.dropna(subset=[target_col])

    if create_textual_description:
        exclude_cols = ["id", target_col]
        if "Project" in df.columns:
            exclude_cols.append("Project")
        feature_cols = [c for c in df.columns if c not in exclude_cols]

        def make_text(row):
            parts = []
            for col in feature_cols:
                val = row[col]
                if pd.isna(val):
                    continue
                col_name = col.replace("Points", "Points ").replace("NonAdjust", " Non Adjust")
                parts.append(f"{col_name} = {val}")
            return ", ".join(parts)

        df["description"] = df.apply(make_text, axis=1)
    else:
        df["description"] = "desharnais project"

    df["effort"] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=["effort"])

    out = df[["description", "effort"]].copy()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False, encoding="utf-8")
    return out
