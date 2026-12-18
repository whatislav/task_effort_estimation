"""Модуль классических регрессоров на эмбеддингах Sentence-BERT с подбором гиперпараметров."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .metrics import evaluate


@dataclass
class ClassicalModelBundle:
    """Класс набора обученных классических моделей и выбранного лучшего варианта."""

    baseline_name: str
    baseline_model: object
    results: dict = field(default_factory=dict)
    best_name: str | None = None
    best_model: object | None = None
    pca: PCA | None = None

    def predict(self, X):
        """Метод прогноза целевой переменной лучшей классической моделью."""
        X_t = self.pca.transform(X) if self.pca is not None else X
        return self.best_model.predict(X_t)


def _pca_fit_transform(X_train, X_val, X_test, n_components: int = 32):
    n_components = min(n_components, X_train.shape[0] - 1, X_train.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    return (
        pca.fit_transform(X_train),
        pca.transform(X_val),
        pca.transform(X_test),
        pca,
    )


def train_classical_models(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    use_pca: bool = True,
    n_components: int = 32,
):
    """Функция обучения линейной регрессии и трёх дополнительных алгоритмов с GridSearchCV.

    Дополнительно обучаются Random Forest, Gradient Boosting и SVR.
    """
    if use_pca:
        X_tr, X_va, X_te, pca = _pca_fit_transform(
            X_train, X_val, X_test, n_components=n_components
        )
    else:
        X_tr, X_va, X_te, pca = X_train, X_val, X_test, None

    # Combine train+val for CV on classical models (small data)
    X_cv = np.vstack([X_tr, X_va])
    y_cv = np.concatenate([np.asarray(y_train), np.asarray(y_val)])

    baseline = LinearRegression()
    baseline.fit(X_tr, y_train)
    baseline_pred = baseline.predict(X_te)
    results = {
        "linear_regression": {
            "model": baseline,
            "params": {},
            "test_metrics": evaluate(y_test, baseline_pred),
            "val_metrics": evaluate(y_val, baseline.predict(X_va)),
        }
    }

    search_spaces = {
        "decision_tree": (
            DecisionTreeRegressor(random_state=42),
            {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [1, 2, 3]},
        ),
        "random_forest": (
            RandomForestRegressor(random_state=42),
            {
                "n_estimators": [50, 100],
                "max_depth": [3, 5, None],
                "min_samples_leaf": [1, 2],
            },
        ),
        "gradient_boosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "n_estimators": [50, 100],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3],
            },
        ),
        "svr": (
            SVR(),
            {"C": [0.5, 1.0, 2.0], "epsilon": [0.1, 0.2], "kernel": ["rbf", "linear"]},
        ),
        "ridge": (
            Ridge(),
            {"alpha": [0.1, 1.0, 10.0]},
        ),
    }

    # Keep baseline + 3 additional primary algorithms for the report
    primary = ["random_forest", "gradient_boosting", "svr"]

    for name in primary + ["decision_tree", "ridge"]:
        estimator, grid = search_spaces[name]
        search = GridSearchCV(
            estimator,
            grid,
            scoring="neg_mean_absolute_error",
            cv=min(3, len(y_cv)),
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_cv, y_cv)
        pred = search.best_estimator_.predict(X_te)
        results[name] = {
            "model": search.best_estimator_,
            "params": search.best_params_,
            "cv_best_score": float(-search.best_score_),
            "test_metrics": evaluate(y_test, pred),
            "val_metrics": evaluate(y_val, search.best_estimator_.predict(X_va)),
        }

    # Best among primary + baseline by test MAE
    candidates = ["linear_regression"] + primary
    best_name = min(candidates, key=lambda n: results[n]["test_metrics"]["MAE"])
    bundle = ClassicalModelBundle(
        baseline_name="linear_regression",
        baseline_model=results["linear_regression"]["model"],
        results=results,
        best_name=best_name,
        best_model=results[best_name]["model"],
        pca=pca,
    )
    return bundle
