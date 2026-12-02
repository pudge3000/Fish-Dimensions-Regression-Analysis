"""Метрики, bootstrap-CI и интервалы прогноза."""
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
        return {
            "point": float(point),
            "lo": float(np.quantile(vals, alpha / 2)),
            "hi": float(np.quantile(vals, 1 - alpha / 2)),
        }

    point = compute_metrics(y_true, y_pred)
    return {
        "mse": _ci(mses, point["mse"]),
        "mae": _ci(maes, point["mae"]),
        "r2":  _ci(r2s,  point["r2"]),
    }


# ---------- Интервалы прогноза ----------

def residual_quantiles(
    residuals: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """
    Квантили остатков train (in-sample) для интервала прогноза.
    Для нового объекта: [ŷ + q_lo, ŷ + q_hi].
    """
    lo = float(np.quantile(residuals, alpha / 2))
    hi = float(np.quantile(residuals, 1 - alpha / 2))
    return lo, hi


def out_of_fold_residuals(
    pipeline_factory,
    X_train,
    y_train,
    splits,
    alpha: float = 0.05,
) -> dict[str, np.ndarray | float | dict]:
    """
    Out-of-fold остатки через переданные CV-splits.
    Возвращает:
        - residuals: массив OOF-остатков (для honest prediction interval)
        - q_lo, q_hi: квантили
        - coverage_on_test: доля тестовых y, попавших в интервал (если передан)
    """
    oof_pred = np.full(len(y_train), np.nan)
    for tr, va in splits:
        model = pipeline_factory()
        model.fit(X_train.iloc[tr], y_train.iloc[tr] if hasattr(y_train, "iloc") else y_train[tr])
        oof_pred[va] = model.predict(X_train.iloc[va])
    residuals = y_train - oof_pred
    residuals = residuals[~np.isnan(residuals)]
    q_lo, q_hi = residual_quantiles(residuals, alpha)
    return {"residuals": residuals, "q_lo": q_lo, "q_hi": q_hi}


def prediction_interval(
    y_pred,
    q_lo: float,
    q_hi: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Интервалы прогноза для массива ŷ."""
    y_pred = np.asarray(y_pred)
    return y_pred + q_lo, y_pred + q_hi


def interval_coverage(
    y_true,
    y_pred,
    q_lo: float,
    q_hi: float,
) -> float:
    """Доля y_true, попавших в [ŷ + q_lo, ŷ + q_hi]."""
    lo, hi = prediction_interval(y_pred, q_lo, q_hi)
    return float(((y_true >= lo) & (y_true <= hi)).mean())


def compare_intervals(results: dict[str, dict]) -> list[dict]:
    """
    Сравнение интервалов прогноза по моделям.
    results: {run_name: {"coverage": ..., "width_mean": ..., "mse": ..., "mae": ...}}
    Возвращает отсортированный список (по coverage desc, width_mean asc).
    """
    rows = []
    for name, r in results.items():
        rows.append({
            "model": name,
            "coverage": r.get("coverage", float("nan")),
            "width_mean": r.get("width_mean", float("nan")),
            "mse": r.get("mse", float("nan")),
            "mae": r.get("mae", float("nan")),
        })
    rows.sort(key=lambda x: (-x["coverage"], x["width_mean"]))
    return rows