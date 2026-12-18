"""Модуль обучения классических моделей и гибридного GA-оценщика с сохранением артефактов."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data.splits import chronological_split
from src.etl_pipeline import run_etl_to_csv_only
from src.features.engineering import encode_descriptions
from src.models.classical import train_classical_models
from src.models.hybrid import HybridEffortEstimator
from src.models.metrics import evaluate
from src.models.serialize import assert_model_loadable, save_hybrid_model
from src.utils.config import PROJECT_ROOT, get_settings


def train_all(
    ga_generations: int = 30,
    ga_population: int = 50,
    skip_ga: bool = False,
):
    settings = get_settings()
    processed = PROJECT_ROOT / "data" / "processed"
    artifacts = Path(settings.model_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    cleaned, features = run_etl_to_csv_only()
    train_df, val_df, test_df = chronological_split(cleaned)

    # Embeddings for classical models
    emb_path = processed / "embeddings.npy"
    if emb_path.exists() and len(np.load(emb_path)) == len(features):
        # Re-encode per split from descriptions to avoid index misalignment
        pass
    X_train = encode_descriptions(train_df["description"], model_name=settings.embedding_model)
    X_val = encode_descriptions(val_df["description"], model_name=settings.embedding_model)
    X_test = encode_descriptions(test_df["description"], model_name=settings.embedding_model)

    classical = train_classical_models(
        X_train,
        train_df["effort"].values,
        X_val,
        val_df["effort"].values,
        X_test,
        test_df["effort"].values,
    )
    joblib.dump(classical, artifacts / "classical_bundle.joblib")

    # Hybrid GA / equal-weights baseline
    baseline = HybridEffortEstimator(k=settings.hybrid_k, model_name=settings.embedding_model)
    baseline.fit(train_df["description"], train_df["effort"])
    baseline_pred = baseline.predict_batch(test_df["description"])
    baseline_metrics = evaluate(test_df["effort"], baseline_pred)

    if skip_ga:
        hybrid = baseline
        hybrid_metrics = baseline_metrics
    else:
        hybrid = HybridEffortEstimator(k=settings.hybrid_k, model_name=settings.embedding_model)
        # Patch optimiser generations via temporary override
        from src.models import ga_optimiser as ga_mod

        original_init = ga_mod.WeightOptimiser.__init__

        def patched_init(self, retriever, k=5, population_size=50, n_generations=30):
            original_init(
                self,
                retriever,
                k=k,
                population_size=ga_population,
                n_generations=ga_generations,
            )

        ga_mod.WeightOptimiser.__init__ = patched_init
        try:
            hybrid.fit(
                train_df["description"],
                train_df["effort"],
                val_df["description"],
                val_df["effort"],
            )
        finally:
            ga_mod.WeightOptimiser.__init__ = original_init

        hybrid_pred = hybrid.predict_batch(test_df["description"])
        hybrid_metrics = evaluate(test_df["effort"], hybrid_pred)

        pred_export = pd.DataFrame(
            {
                "description": test_df["description"],
                "effort_true": test_df["effort"],
                "predicted_effort_ga": hybrid_pred,
                "predicted_effort_baseline": baseline_pred,
                "source_file": test_df.get("source_file", ""),
            }
        )
        pred_export.to_csv(processed / "predictions_test.csv", index=False, encoding="utf-8")

    save_hybrid_model(hybrid, artifacts / "hybrid")
    load_meta = assert_model_loadable(artifacts / "hybrid")

    classical_summary = {
        name: {
            "params": info.get("params", {}),
            "test_metrics": info["test_metrics"],
            "cv_best_score": info.get("cv_best_score"),
        }
        for name, info in classical.results.items()
    }

    summary = {
        "split_sizes": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "classical": classical_summary,
        "classical_best": classical.best_name,
        "baseline_equal_weights": baseline_metrics,
        "hybrid_ga": hybrid_metrics,
        "model_load_check": load_meta,
    }
    (processed / "experiment_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (artifacts / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ga-generations", type=int, default=30)
    parser.add_argument("--ga-population", type=int, default=50)
    parser.add_argument("--skip-ga", action="store_true")
    args = parser.parse_args()
    result = train_all(
        ga_generations=args.ga_generations,
        ga_population=args.ga_population,
        skip_ga=args.skip_ga,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
