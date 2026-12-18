import numpy as np

from src.models.classical import train_classical_models


def test_classical_models_small():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(40, 16))
    y_train = X_train[:, 0] * 2 + rng.normal(scale=0.1, size=40) + 3
    X_val = rng.normal(size=(10, 16))
    y_val = X_val[:, 0] * 2 + 3
    X_test = rng.normal(size=(10, 16))
    y_test = X_test[:, 0] * 2 + 3

    bundle = train_classical_models(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        use_pca=True,
        n_components=8,
    )
    assert "linear_regression" in bundle.results
    assert "random_forest" in bundle.results
    assert "gradient_boosting" in bundle.results
    assert "svr" in bundle.results
    assert bundle.best_name is not None
    preds = bundle.predict(X_test)
    assert len(preds) == len(y_test)
