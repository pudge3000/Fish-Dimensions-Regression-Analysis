"""
Загрузка сохранённой модели и оценка на тесте.
Запуск:
    python -m src.evaluate --model-uri runs:/<run_id>/model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow.sklearn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import frozen_split, load_raw
from src.metrics import bootstrap_ci, compute_metrics


def main(model_uri: str):
    df = load_raw("assets/data/Fish.csv")
    _, test_df, _, _ = frozen_split(df)
    y = test_df["Weight"].values
    X = test_df.drop(columns=["Weight"])

    model = mlflow.sklearn.load_model(model_uri)
    pred = model.predict(X)
    print("Metrics:", compute_metrics(y, pred))
    print("Bootstrap 95% CI:", bootstrap_ci(y, pred))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-uri", required=True)
    main(p.parse_args().model_uri)