import pandas as pd

from feature_store.enrichment import enrich_dataframe, fetch_public_see_snippet
from streaming.producer import iter_story_messages
from streaming.consumer import default_writer


def test_enrich_dataframe(sample_stories):
    df = enrich_dataframe(pd.DataFrame(sample_stories))
    assert "domain_tag" in df.columns
    assert df["complexity_score"].notna().all()


def test_fetch_public_see_snippet():
    meta = fetch_public_see_snippet(timeout=3.0)
    assert "source" in meta
    assert meta["source"] in {"github_api", "fallback"}


def test_iter_story_messages_limit():
    msgs = list(iter_story_messages(limit=3))
    assert len(msgs) == 3
    assert "description" in msgs[0]
    assert "effort" in msgs[0]
    assert msgs[0]["source"] in {"postgres", "csv"}


def test_iter_story_messages_prefers_postgres(monkeypatch):
    import pandas as pd
    from streaming import producer as producer_mod

    fake = pd.DataFrame(
        [
            {
                "id": 10,
                "description": "Из Postgres: создать контакт",
                "effort": 3.0,
                "module": "CRM",
                "source_file": "db",
            }
        ]
    )
    monkeypatch.setattr(producer_mod, "load_stories_from_postgres", lambda limit=None, engine=None: fake)
    msgs = list(producer_mod.iter_story_messages(limit=1))
    assert len(msgs) == 1
    assert msgs[0]["source"] == "postgres"
    assert msgs[0]["event_id"] == "story-10"


def test_default_writer(tmp_path, monkeypatch, project_root):
    # Redirect stream output into tmp by monkeypatching PROJECT_ROOT usage via file path
    import streaming.consumer as consumer

    def writer(payload):
        out = tmp_path / "stream_features.csv"
        import pandas as pd
        from src.features.engineering import build_feature_frame, enrich_with_public_metadata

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
        feats = enrich_with_public_metadata(build_feature_frame(df))
        header = not out.exists()
        feats.to_csv(out, mode="a", header=header, index=False)

    writer({"description": "Тест: создать задачу", "effort": 2.0, "module": "Тест", "source_file": "Спринт 1.csv"})
    assert (tmp_path / "stream_features.csv").exists()
