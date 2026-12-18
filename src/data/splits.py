"""Модуль хронологического разбиения train/validation/test по спринтам и командам."""

import re

import pandas as pd


def extract_sprint_number(source_file: str) -> int:
    """Функция извлечения номера спринта из имени файла вида '... Спринт 7.csv'."""
    if source_file is None or (isinstance(source_file, float) and pd.isna(source_file)):
        return 0
    match = re.search(r"[Сс]принт\s*(\d+)", str(source_file))
    if match:
        return int(match.group(1))
    match = re.search(r"[Ss]print\s*(\d+)", str(source_file))
    if match:
        return int(match.group(1))
    return 0


def extract_team_number(source_file: str) -> int:
    """Функция извлечения номера команды из имени файла вида '(Team 1) - ...'."""
    if source_file is None or (isinstance(source_file, float) and pd.isna(source_file)):
        return 0
    match = re.search(r"[Tt]eam\s*(\d+)", str(source_file))
    if match:
        return int(match.group(1))
    match = re.search(r"\(Team\s*(\d+)\)", str(source_file))
    if match:
        return int(match.group(1))
    return 0


def chronological_split(
    df: pd.DataFrame,
    source_col: str = "source_file",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
):
    """Функция хронологического разбиения, упорядоченного по (team, sprint, source_file).

    Учёт team+sprint не схлопывает обе команды в один бакет спринта, иначе
    в тесте почти не остаётся строк, если поздние спринты есть только у одной команды.
    """
    data = df.copy()
    if "sprint" not in data.columns:
        data["sprint"] = data[source_col].map(extract_sprint_number)
    if "team" not in data.columns:
        data["team"] = data[source_col].map(extract_team_number)

    data = data.sort_values(["team", "sprint", source_col]).reset_index(drop=True)
    n = len(data)
    if n == 0:
        return data.copy(), data.copy(), data.copy()

    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    if val_end >= n:
        val_end = n - 1
    if train_end >= val_end:
        train_end = max(1, val_end - 1)

    train = data.iloc[:train_end].reset_index(drop=True)
    val = data.iloc[train_end:val_end].reset_index(drop=True)
    test = data.iloc[val_end:].reset_index(drop=True)
    return train, val, test
