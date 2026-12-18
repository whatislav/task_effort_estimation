from src.etl_pipeline import run_etl_to_csv_only


def test_etl_csv_only(project_root):
    cleaned, features = run_etl_to_csv_only()
    assert len(cleaned) >= 50
    assert len(features) == len(cleaned)
    assert (project_root / "data" / "processed" / "cleaned_stories.csv").exists()
    assert (project_root / "data" / "processed" / "features.csv").exists()
    assert (project_root / "data" / "processed" / "embeddings.npy").exists()
    for col in ["text_len", "sprint", "domain_tag", "complexity_score", "emb_norm"]:
        assert col in features.columns
