"""Модуль локального обогащения признаков и опциональных HTTP-метаданных."""

from __future__ import annotations

import json
from urllib.request import Request, urlopen

import pandas as pd

from src.features.engineering import build_feature_frame, enrich_with_public_metadata


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Функция применения локальных правил обогащения без сетевых запросов."""
    return enrich_with_public_metadata(build_feature_frame(df))


def fetch_public_see_snippet(timeout: float = 5.0) -> dict:
    """Функция опционального обогащения через публичный HTTP API.

    Запрашивает GitHub API за метаданными известного репозитория по
    оценке трудоёмкости ПО. Ошибки сети не фатальны.
    """
    url = "https://api.github.com/repos/se4ai/awesome-software-effort-estimation"
    req = Request(url, headers={"User-Agent": "effort-estimation-etl/1.0"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "source": "github_api",
            "full_name": data.get("full_name"),
            "description": data.get("description"),
            "stars": data.get("stargazers_count"),
            "html_url": data.get("html_url"),
        }
    except Exception as exc:  # noqa: BLE001
        # Fallback static enrichment metadata if network is unavailable
        return {
            "source": "fallback",
            "full_name": "local/software-effort-estimation",
            "description": "Offline enrichment metadata for SEE projects",
            "stars": 0,
            "html_url": None,
            "error": str(exc),
        }


if __name__ == "__main__":
    print(fetch_public_see_snippet())
