"""
Обучение E0–E4, логирование в MLflow.
Запуск:
    python -m src.train
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import data_version, frozen_split, load_raw
from src.features import add_vproxy, build_preprocessor
from src.metrics import (
    bootstrap_ci,
    compare_intervals,
    compute_metrics,
    interval_coverage,
    out_of_fold_residuals,
    prediction_interval,
    residual_quantiles,
)
from sklearn.model_selection import (
    GroupKFold, StratifiedGroupKFold, cross_validate,
)
from sklearn.base import clone

# ---------- вспомогательное ----------

def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def load_config(path: str = "configs/experiments.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

def _make_splits(X, y, groups, config, mode="stratified_group"):
    """Возвращает (splitter, list_of_splits) — те же, что в cv_score."""
    n = config["cv"]["n_splits"]
    rs = config["cv"]["random_state"]
    if mode == "group":
        splitter = GroupKFold(n_splits=n)
        splits = list(splitter.split(X, y, groups))
    else:
        y_bins = np.digitize(y, bins=np.quantile(y, [1/3, 2/3]))
        splitter = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=rs)
        splits = list(splitter.split(X, y_bins, groups))
    return splitter, splits


def plot_prediction_intervals(y_true, y_pred, lo, hi, path, title):
    """График: истина, прогноз и интервал прогноза, отсортированный по ŷ."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    lo = np.asarray(lo)
    hi = np.asarray(hi)
    order = np.argsort(y_pred)
    idx = np.arange(len(y_pred))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(
        idx, y_pred[order],
        yerr=[y_pred[order] - lo[order], hi[order] - y_pred[order]],
        fmt="o", color="C0", ecolor="C0", alpha=0.5, capsize=3,
        label="prediction ± 95% PI",
    )
    ax.scatter(idx, y_true[order], color="C3", s=25, label="true", zorder=3)
    ax.set_xlabel("test sample (sorted by prediction)")
    ax.set_ylabel("Weight, г")
    ax.set_title(f"{title}: prediction intervals (95%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_ci_comparison(results: dict, path: Path):
    """Сравнение bootstrap-CI метрик по моделям (error bars)."""
    names = list(results.keys())
    mse_lo = [results[n]["mse_ci"][0] for n in names]
    mse_hi = [results[n]["mse_ci"][1] for n in names]
    mse_pt = [results[n]["mse"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(names))
    ax.errorbar(
        x, mse_pt,
        yerr=[np.array(mse_pt) - np.array(mse_lo),
              np.array(mse_hi) - np.array(mse_pt)],
        fmt="o", capsize=5, color="C0",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("Test MSE (95% bootstrap CI)")
    ax.set_title("Bootstrap CI метрик по моделям")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

def plot_residuals(y_true, y_pred, path: Path, title: str):
    res = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_pred, res, alpha=0.6)
    axes[0].axhline(0, color="red", ls="--")
    axes[0].set_xlabel("predicted Weight")
    axes[0].set_ylabel("residual = y - ŷ")
    axes[0].set_title(f"{title}: residuals vs prediction")

    axes[1].scatter(y_true, y_pred, alpha=0.6)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[1].plot(lim, lim, "r--")
    axes[1].set_xlabel("true Weight")
    axes[1].set_ylabel("predicted Weight")
    axes[1].set_title(f"{title}: predicted vs true")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def top_errors_table(test_df: pd.DataFrame, y_pred, k: int = 5) -> pd.DataFrame:
    df = test_df.copy()
    df["pred"] = y_pred
    df["abs_err"] = (df["Weight"] - df["pred"]).abs()
    return df.nlargest(k, "abs_err")


def group_mae(df: pd.DataFrame, y_pred, by: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp["pred"] = y_pred
    tmp["abs_err"] = (tmp["Weight"] - tmp["pred"]).abs()
    return tmp.groupby(by)["abs_err"].agg(["mean", "count"]).rename(
        columns={"mean": "MAE", "count": "n"}
    ).reset_index()


# ---------- основной сценарий ----------

def run(config: dict):
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    data_path = config["data"]["path"]
    df = load_raw(data_path)
    ver = data_version(data_path)

    train_df, test_df, idx_tr, idx_te = frozen_split(
        df,
        target=config["data"]["target"],
        test_size=config["data"]["test_size"],
        random_state=config["data"]["random_state"],
        stratify_by=config["data"]["stratify_by"],
    )

    y_tr, y_te = train_df["Weight"].values, test_df["Weight"].values
    base_numeric = config["features"]["numeric_base"]
    cat_cols = config["features"]["categorical"]

    # общая CV-схема
    cv = GroupKFold(n_splits=config["cv"]["n_splits"])

    def cv_score(pipeline, X_train, y_train, groups, config, mode="stratified_group"):
        """mode: 'stratified_group' (primary) или 'group' (diagnostic)."""
        n = config["cv"]["n_splits"]
        rs = config["cv"]["random_state"]

        if mode == "group":
            splitter = GroupKFold(n_splits=n)
            splits = list(splitter.split(X_train, y_train, groups))
        else:
            # стратификация по бинам веса, группы — по Species
            y_bins = np.digitize(y_train, bins=np.quantile(y_train, [1 / 3, 2 / 3]))
            splitter = StratifiedGroupKFold(n_splits=n, shuffle=True,
                                            random_state=rs)
            splits = list(splitter.split(X_train, y_bins, groups))

        scores = cross_validate(
            pipeline, X_train, y_train,
            cv=splits,
            scoring=("neg_mean_squared_error", "neg_mean_absolute_error", "r2"),
            return_train_score=False,
        )
        return {
            "mse_mean": -scores["test_neg_mean_squared_error"].mean(),
            "mse_std": scores["test_neg_mean_squared_error"].std(),
            "mae_mean": -scores["test_neg_mean_absolute_error"].mean(),
            "mae_std": scores["test_neg_mean_absolute_error"].std(),
            "r2_mean": scores["test_r2"].mean(),
            "r2_std": scores["test_r2"].std(),
        }

    results = {}

    def finalize(run_name, pipeline, X_train, X_test, y_train, y_test,
                 groups_train, extra_params=None):
        """Обучение, CV (primary + group), тест, метрики, bootstrap CI, артефакты."""
        with mlflow.start_run(run_name=run_name):
            params = {
                "data_version": ver,
                "test_size": config["data"]["test_size"],
                "random_state": config["data"]["random_state"],
                "features_numeric": json.dumps(base_numeric),
                "features_categorical": json.dumps(cat_cols),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "split_train_idx": json.dumps(idx_tr),
                "split_test_idx": json.dumps(idx_te),
            }
            if extra_params:
                params.update(extra_params)
            mlflow.log_params(params)
            mlflow.set_tags({"git_commit": git_commit(),
                             "python": sys.version.split()[0]})

            # --- CV: primary (StratifiedKFold) + diagnostic (GroupKFold) ---
            cv_primary = cv_score(pipeline, X_train, y_train, groups_train,
                                config=config, mode="stratified_group")
            cv_diag    = cv_score(pipeline, X_train, y_train, groups_train,
                                config=config, mode="group")

            mlflow.log_metrics({f"cv_{k}": v for k, v in cv_primary.items()})
            mlflow.log_metrics({f"cv_group_{k}": v for k, v in cv_diag.items()})

            # --- fit + test ---
            pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_test)

            # --- защита от отрицательных/невозможных предсказаний ---
            n_negative = int((pred < 0).sum())
            n_over_2000 = int((pred > 2000).sum())
            mlflow.log_metrics({
                "n_negative_pred": n_negative,
                "n_over_2000_pred": n_over_2000,
            })
            if n_negative > 0:
                print(f"[{run_name}] WARNING: {n_negative} negative predictions!")
            if n_over_2000 > 0:
                print(f"[{run_name}] WARNING: {n_over_2000} predictions > 2000 g "
                      f"(max Weight in train = {train_df['Weight'].max():.0f})")

            metrics = compute_metrics(y_test, pred)
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})

            # --- Bootstrap CI метрик ---
            ci = bootstrap_ci(
                y_test, pred,
                n_boot=config["bootstrap"]["n_boot"],
                alpha=config["bootstrap"]["alpha"],
                random_state=config["bootstrap"]["random_state"],
            )
            for k, v in ci.items():
                mlflow.log_metric(f"{k}_ci_lo", v["lo"])
                mlflow.log_metric(f"{k}_ci_hi", v["hi"])

            # --- Интервалы прогноза: OOF-остатки ---
            # те же splits, что в primary CV (StratifiedGroupKFold)
            _, primary_splits = _make_splits(
                X_train, y_train, groups_train, config=config, mode="stratified_group",
            )
            oof = out_of_fold_residuals(
                pipeline_factory=lambda: clone(pipeline),
                X_train=X_train, y_train=y_train, splits=primary_splits,
                alpha=config["bootstrap"]["alpha"],
            )
            q_lo, q_hi = oof["q_lo"], oof["q_hi"]
            width_mean = float(q_hi - q_lo)
            coverage = interval_coverage(y_test, pred, q_lo, q_hi)

            mlflow.log_metrics({
                "pi_q_lo": q_lo,
                "pi_q_hi": q_hi,
                "pi_width_mean": width_mean,
                "pi_coverage": coverage,
            })

            # --- артефакты ---
            art = Path("mlruns_artifacts") / run_name
            art.mkdir(parents=True, exist_ok=True)

            # --- Артефакт: интервалы прогноза на тесте ---
            lo_arr, hi_arr = prediction_interval(pred, q_lo, q_hi)
            pi_df = test_df.copy()
            pi_df["pred"] = pred
            pi_df["pi_lo"] = lo_arr
            pi_df["pi_hi"] = hi_arr
            pi_df["covered"] = (pi_df["Weight"] >= lo_arr) & (pi_df["Weight"] <= hi_arr)
            pi_df.to_csv(art / "prediction_intervals.csv", index=False)
            mlflow.log_artifact(str(art / "prediction_intervals.csv"))

            # --- График: интервалы прогноза ---
            plot_prediction_intervals(
                y_true=y_test, y_pred=pred,
                lo=lo_arr, hi=hi_arr,
                path=art / "prediction_intervals.png",
                title=run_name,
            )
            mlflow.log_artifact(str(art / "prediction_intervals.png"))

            

            preds_df = test_df.copy()
            preds_df["pred"] = pred
            preds_df["residual"] = preds_df["Weight"] - preds_df["pred"]
            preds_df.to_csv(art / "predictions.csv", index=False)
            mlflow.log_artifact(str(art / "predictions.csv"))

            plot_residuals(y_test, pred, art / "residuals.png", run_name)
            mlflow.log_artifact(str(art / "residuals.png"))

            top = top_errors_table(test_df, pred)
            top.to_csv(art / "top_errors.csv", index=False)
            mlflow.log_artifact(str(art / "top_errors.csv"))

            by_species = group_mae(test_df, pred, "Species")
            by_species.to_csv(art / "mae_by_species.csv", index=False)
            mlflow.log_artifact(str(art / "mae_by_species.csv"))

            # --- сохранение модели (skops trusted types) ---
            TRUSTED = config["mlflow"].get("skops_trusted_types", ["numpy.dtype"])
            try:
                mlflow.sklearn.log_model(
                    pipeline, name="model", skops_trusted_types=TRUSTED,
                )
            except TypeError:
                mlflow.sklearn.log_model(
                    pipeline, artifact_path="model", skops_trusted_types=TRUSTED,
                )

            results[run_name] = {
                **metrics,
                "cv_mse":       cv_primary["mse_mean"],
                "cv_mae":       cv_primary["mae_mean"],
                "cv_r2":        cv_primary["r2_mean"],
                "cv_group_mse": cv_diag["mse_mean"],
                "cv_group_mae": cv_diag["mae_mean"],
                "cv_group_r2":  cv_diag["r2_mean"],
                "mse_ci": (ci["mse"]["lo"], ci["mse"]["hi"]),
                "mae_ci": (ci["mae"]["lo"], ci["mae"]["hi"]),
                "r2_ci":  (ci["r2"]["lo"],  ci["r2"]["hi"]),
                "n_negative": n_negative,
                "n_over_2000": n_over_2000,
                # --- новые поля для §10 ---
                "pi_q_lo": q_lo,
                "pi_q_hi": q_hi,
                "coverage": coverage,
                "width_mean": width_mean,
            }
            return pipeline, pred, ci

    groups_tr = train_df[config["data"]["group_col"]].values
    # ---------- E0: naive ----------
    from sklearn.dummy import DummyRegressor
    for strategy in ("mean", "median"):
        pipe = Pipeline([
            ("preprocess", build_preprocessor(base_numeric, cat_cols)),
            ("reg", DummyRegressor(strategy=strategy)),
        ])
        finalize(f"E0_{strategy}", pipe, train_df, test_df, y_tr, y_te, groups_tr,
                 extra_params={"model": f"Dummy({strategy})"})

    # ---------- E1: LinearRegression ----------
    for use_log in (False, True):
        if use_log:
            y_tr_use = np.log1p(y_tr)
        else:
            y_tr_use = y_tr

        pipe = Pipeline([
            ("preprocess", build_preprocessor(base_numeric, cat_cols)),
            ("reg", LinearRegression()),
        ])
        # log-трансформация: оборачиваем в TransformedTargetRegressor
        if use_log:
            from sklearn.compose import TransformedTargetRegressor
            pipe = Pipeline([
                ("preprocess", build_preprocessor(base_numeric, cat_cols)),
                ("reg", TransformedTargetRegressor(
                    regressor=LinearRegression(),
                    func=np.log1p, inverse_func=np.expm1,
                )),
            ])
        finalize(f"E1_linear{'_log' if use_log else ''}",
                 pipe, train_df, test_df, y_tr, y_te, groups_tr,
                 extra_params={"model": "LinearRegression", "log_target": use_log})

    # ---------- E2: Ridge (подбор alpha по CV) ----------
    best_alpha, best_cv = None, np.inf
    for alpha in config["models"]["ridge_alphas"]:
        pipe = Pipeline([
            ("preprocess", build_preprocessor(base_numeric, cat_cols)),
            ("reg", Ridge(alpha=alpha)),
        ])
        m = cv_score(pipe, train_df, y_tr, groups_tr, config=config,
             mode="stratified_group")
        if m["mse_mean"] < best_cv:
            best_cv, best_alpha = m["mse_mean"], alpha

    pipe = Pipeline([
        ("preprocess", build_preprocessor(base_numeric, cat_cols)),
        ("reg", Ridge(alpha=best_alpha)),
    ])
    finalize("E2_ridge", pipe, train_df, test_df, y_tr, y_te, groups_tr,
             extra_params={"model": "Ridge", "alpha": best_alpha})

    # ---------- E3: HistGradientBoosting ----------
    hgb_params = config["models"]["hgb"]
    pipe = Pipeline([
        ("preprocess", build_preprocessor(base_numeric, cat_cols)),
        ("reg", HistGradientBoostingRegressor(**hgb_params)),
    ])
    finalize("E3_hgb", pipe, train_df, test_df, y_tr, y_te, groups_tr,
             extra_params={"model": "HistGradientBoosting", **hgb_params})

    # ---------- E4: Vproxy (на Ridge — устойчив к мультиколлинеарности) ----------
    if config["features"]["add_vproxy"]:
        train_v = add_vproxy(train_df)
        test_v = add_vproxy(test_df)
        num_v = base_numeric + ["Vproxy"]
        pipe = Pipeline([
            ("preprocess", build_preprocessor(num_v, cat_cols)),
            ("reg", Ridge(alpha=best_alpha)),
        ])
        finalize("E4_ridge_vproxy", pipe, train_v, test_v, y_tr, y_te, groups_tr,
                 extra_params={"model": "Ridge", "alpha": best_alpha,
                               "features": json.dumps(num_v)})
        # Контроль: линейная без Vproxy — для сравнения мультиколлинеарности
        pipe_lin = Pipeline([
            ("preprocess", build_preprocessor(base_numeric, cat_cols)),
            ("reg", LinearRegression()),
        ])
        pipe_lin_v = Pipeline([
            ("preprocess", build_preprocessor(num_v, cat_cols)),
            ("reg", LinearRegression()),
        ])
        finalize("E4_linear_vproxy", pipe_lin_v, train_v, test_v, y_tr, y_te, groups_tr,
                 extra_params={"model": "LinearRegression", "with_vproxy": True})

    # --- сводка ---
    summary = pd.DataFrame(results).T
    summary.to_csv("reports/summary.csv")

    # --- §10: сравнение интервалов прогноза ---
    interval_rows = compare_intervals(results)
    intervals_df = pd.DataFrame(interval_rows)
    intervals_df.to_csv("reports/prediction_intervals_comparison.csv", index=False)
    mlflow.log_artifact("reports/prediction_intervals_comparison.csv")

    plot_ci_comparison(results, Path("reports/bootstrap_ci_comparison.png"))

    print("\n=== SUMMARY ===")
    print(summary.round(3).to_string())
    print("\n=== PREDICTION INTERVALS (§10) ===")
    print(intervals_df.round(3).to_string(index=False))
    return results


if __name__ == "__main__":
    cfg = load_config()
    run(cfg)