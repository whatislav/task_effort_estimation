"""Модуль разбора CSV-экспортов sprint/CRM user stories в description и effort."""

from pathlib import Path

import numpy as np
import pandas as pd


def _col_name(df, col):
    if isinstance(col, int):
        return df.columns[col]
    return col


def _get_series(df, col):
    if isinstance(col, int):
        return df.iloc[:, col]
    return df[col]


def parse_user_stories_csv(
    file_path,
    effort_column="Total",
    module_col=0,
    text_col=1,
    header="auto",
):
    """Функция разбора CSV с user stories в колонки description и effort.

    header: None | 0 | 'auto'. При 'auto' предпочитается строка заголовков,
    если найдены известные имена колонок или указанная колонка effort.
    """
    if header == "auto":
        df_h = pd.read_csv(file_path, header=0, encoding="utf-8")
        has_named_effort = isinstance(effort_column, str) and effort_column in df_h.columns
        has_header_markers = (
            "Sum - Story Points" in df_h.columns
            or "Пользовательская история" in df_h.columns
        )
        if has_named_effort or has_header_markers:
            df_raw = df_h
        else:
            df_raw = pd.read_csv(file_path, header=None, encoding="utf-8")
            if df_raw.shape[1] < 5:
                df_raw = pd.read_csv(file_path, header=0, encoding="utf-8")
    elif header == 0:
        df_raw = pd.read_csv(file_path, header=0, encoding="utf-8")
    else:
        df_raw = pd.read_csv(file_path, header=None, encoding="utf-8")
        if df_raw.shape[1] < 5:
            df_raw = pd.read_csv(file_path, header=0, encoding="utf-8")

    mod_name = _col_name(df_raw, module_col)
    text_name = _col_name(df_raw, text_col)

    if isinstance(effort_column, str) and effort_column in df_raw.columns:
        effort_idx = df_raw.columns.get_loc(effort_column)
    elif isinstance(effort_column, str):
        effort_idx = -1
    else:
        effort_idx = effort_column

    mod = _get_series(df_raw, module_col).replace("", np.nan).ffill()
    if isinstance(module_col, int):
        df_raw.iloc[:, module_col] = mod
    else:
        df_raw[module_col] = mod

    df_raw = df_raw.dropna(subset=[text_name])

    tx = _get_series(df_raw, text_col).astype(str).str.strip()
    df_raw = df_raw.loc[tx.str.len() >= 3].copy()

    descriptions = []
    modules = []
    for _, row in df_raw.iterrows():
        module = row[mod_name] if pd.notna(row[mod_name]) else ""
        story = row[text_name]
        module = str(module).strip()
        story = str(story).strip()
        if module and module != "nan":
            full_text = f"{module}: {story}"
        else:
            full_text = story
        descriptions.append(full_text)
        modules.append(module if module != "nan" else "")

    if isinstance(effort_idx, int) and effort_idx >= 0:
        efforts = pd.to_numeric(df_raw.iloc[:, effort_idx], errors="coerce")
    else:
        efforts = pd.to_numeric(df_raw[effort_column], errors="coerce")

    valid_mask = efforts.notna() & (efforts > 0)
    descriptions = [desc for i, desc in enumerate(descriptions) if valid_mask.iloc[i]]
    modules = [m for i, m in enumerate(modules) if valid_mask.iloc[i]]
    efforts = efforts[valid_mask]

    result_df = pd.DataFrame(
        {
            "description": descriptions,
            "effort": efforts.values,
            "module": modules,
        }
    )
    return result_df


def merge_real_company_csvs(
    data_dir,
    save_path=None,
    pattern="*.csv",
    effort_column="Sum - Story Points",
    module_col=0,
    text_col=1,
    header="auto",
    source_column="source_file",
):
    """Функция объединения всех sprint CSV из каталога в один DataFrame."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {pattern!r} in {data_dir}")

    parts = []
    for path in paths:
        df = parse_user_stories_csv(
            path,
            effort_column=effort_column,
            module_col=module_col,
            text_col=text_col,
            header=header,
        )
        if source_column:
            df = df.copy()
            df[source_column] = path.name
        parts.append(df)

    out = pd.concat(parts, ignore_index=True)

    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(p, index=False, encoding="utf-8")

    return out
