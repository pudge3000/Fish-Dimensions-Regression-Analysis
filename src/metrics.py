"""Метрики и bootstrap-доверительные интервалы."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "mse": float(mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def bootstrap_ci(
    y_true,
    y_pred,
    n_boot: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """
    Доверительные интервалы метрик методом bootstrap (resampling с возвращением).
    Возвращает для каждой метрики: point, lo, hi.
    """
    rng = np.random.default_rng(random_state)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    idx = np.arange(n)

    mses, maes, r2s = [], [], []
    for _ in range(n_boot):
        b = rng.choice(idx, size=n, replace=True)
        yt, yp = y_true[b], y_pred[b]
        mses.append(mean_squared_error(yt, yp))
        maes.append(mean_absolute_error(yt, yp))
        r2s.append(r2_score(yt, yp))

    def _ci(vals, point):
        lo = np.quantile(vals, alpha / 2)
        hi = np.quantile(vals, 1 - alpha / 2)
        return {"point": float(point), "lo": float(lo), "hi": float(hi)}

    point = compute_metrics(y_true, y_pred)
    return {
        "mse": _ci(mses, point["mse"]),
        "mae": _ci(maes, point["mae"]),
        "r2":  _ci(r2s,  point["r2"]),
    }


def prediction_interval(
    residuals: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Интервал прогноза: квантили остатков на train (in-sample).
    Для нового y_hat: [y_hat + q_lo, y_hat + q_hi].
    """
    lo = np.quantile(residuals, alpha / 2)
    hi = np.quantile(residuals, 1 - alpha / 2)
    return float(lo), float(hi)