"""Модуль метрик качества оценки трудоёмкости."""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate(y_true, y_pred):
    """Функция расчёта MAE, RMSE, MBRE и Pred(25) для прогнозов трудоёмкости."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.minimum(y_true, y_pred)
    denom = np.where(denom == 0, 1e-8, denom)
    mbre = float(np.mean(np.abs(y_true - y_pred) / denom))
    within_25 = float(np.mean((np.abs(y_true - y_pred) / np.maximum(y_true, 1e-8)) <= 0.25))
    return {
        "MAE": float(mae),
        "RMSE": rmse,
        "MBRE": mbre,
        "Pred(25)": within_25,
    }
