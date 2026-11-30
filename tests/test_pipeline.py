"""Минимальные тесты из §7 задания."""
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import frozen_split, load_raw
from src.features import build_preprocessor
from src.metrics import compute_metrics


@pytest.fixture
def df():
    return load_raw("assets/data/Fish.csv")


def test_split_disjoint(df):
    _, _, idx_tr, idx_te = frozen_split(df)
    assert set(idx_tr).isdisjoint(set(idx_te))
    assert len(idx_tr) + len(idx_te) == len(df)


def test_pipeline_handles_unknown_category():
    numeric = ["Length1", "Length2", "Length3", "Height", "Width"]
    cat = ["Species"]
    pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric, cat)),
        ("reg", Ridge(alpha=1.0)),
    ])
    train = pd.DataFrame({
        "Length1": [20, 22, 24], "Length2": [22, 24, 26],
        "Length3": [24, 26, 28], "Height": [6, 7, 8],
        "Width": [3, 3.5, 4], "Species": ["Roach", "Bream", "Perch"],
    })
    y = np.array([100, 200, 300])
    pipe.fit(train, y)

    test = pd.DataFrame({
        "Length1": [21], "Length2": [23], "Length3": [25],
        "Height": [6.5], "Width": [3.2], "Species": ["NEW_SPECIES"],
    })
    pred = pipe.predict(test)
    assert len(pred) == 1
    assert np.isfinite(pred).all()


def test_prediction_length_and_finiteness(df):
    train, test, _, _ = frozen_split(df)
    numeric = ["Length1", "Length2", "Length3", "Height", "Width"]
    pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric, ["Species"])),
        ("reg", Ridge(alpha=1.0)),
    ])
    pipe.fit(train.drop(columns=["Weight"]), train["Weight"])
    pred = pipe.predict(test.drop(columns=["Weight"]))
    assert len(pred) == len(test)
    assert np.isfinite(pred).all()


def test_metrics_manual():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    m = compute_metrics(y_true, y_pred)
    assert m["mse"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(0.0)
    assert m["r2"] == pytest.approx(1.0)

    y_pred = np.array([2.0, 2.0, 2.0])  # константа = среднее
    m = compute_metrics(y_true, y_pred)
    assert m["r2"] == pytest.approx(0.0)


def test_saved_pipeline_reproducible(df, tmp_path):
    import joblib
    train, test, _, _ = frozen_split(df)
    numeric = ["Length1", "Length2", "Length3", "Height", "Width"]
    pipe = Pipeline([
        ("preprocess", build_preprocessor(numeric, ["Species"])),
        ("reg", Ridge(alpha=1.0)),
    ])
    pipe.fit(train.drop(columns=["Weight"]), train["Weight"])
    pred1 = pipe.predict(test.drop(columns=["Weight"]))

    path = tmp_path / "pipe.joblib"
    joblib.dump(pipe, path)
    pipe2 = joblib.load(path)
    pred2 = pipe2.predict(test.drop(columns=["Weight"]))
    np.testing.assert_allclose(pred1, pred2, rtol=1e-9)