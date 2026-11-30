"""Загрузка данных и замороженное разбиение."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Weight"
GROUP_COL = "Species"


def load_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # BOM в первой колонке у исходного файла
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    return df


def data_version(path: str | Path) -> str:
    """SHA256 файла данных — фиксируем версию в MLflow."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def frozen_split(
    df: pd.DataFrame,
    target: str = TARGET,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_by: str | None = GROUP_COL,
):
    """
    Замороженный split. Стратификация по виду рыбы,
    чтобы в тесте были представлены все виды.
    Возвращаем индексы — их можно логировать в MLflow.
    """
    X = df.drop(columns=[target])
    y = df[target]
    strat = df[stratify_by] if stratify_by else None

    idx_train, idx_test = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=strat,
    )
    # Проверка: непересечение
    assert set(idx_train).isdisjoint(set(idx_test))
    return (
        df.loc[idx_train].reset_index(drop=True),
        df.loc[idx_test].reset_index(drop=True),
        sorted(idx_train.tolist()),
        sorted(idx_test.tolist()),
    )