from pathlib import Path

import pandas as pd

from src.data.parse_real_company import merge_real_company_csvs, parse_user_stories_csv
from src.data.splits import chronological_split, extract_sprint_number


def test_extract_sprint_number():
    assert extract_sprint_number("Sprints (Team 1) - Спринт 7.csv") == 7
    assert extract_sprint_number("Sprint 3.csv") == 3
    assert extract_sprint_number(None) == 0


def test_parse_real_company_csvs(project_root):
    data_dir = project_root / "data" / "raw" / "real_company_data"
    df = merge_real_company_csvs(data_dir)
    assert len(df) >= 50
    assert {"description", "effort", "source_file"}.issubset(df.columns)
    assert (df["effort"] > 0).all()
    assert df["description"].str.len().min() >= 3


def test_parse_single_csv(project_root, tmp_path):
    data_dir = project_root / "data" / "raw" / "real_company_data"
    sample = next(data_dir.glob("*.csv"))
    df = parse_user_stories_csv(sample, effort_column="Sum - Story Points")
    assert len(df) >= 1
    assert "description" in df.columns


def test_chronological_split(sample_stories):
    rows = []
    for team in (1, 2):
        for sprint in range(1, 5):
            rows.append(
                {
                    "description": f"story team {team} sprint {sprint}",
                    "effort": float(sprint),
                    "module": "M",
                    "source_file": f"(Team {team}) - Спринт {sprint}.csv",
                }
            )
    df = pd.DataFrame(rows)
    train, val, test = chronological_split(df)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert len(train) + len(val) + len(test) == len(df)
    # Ordering preserved: first train index comes before first test chronologically
    assert train.iloc[0]["team"] <= test.iloc[-1]["team"]
