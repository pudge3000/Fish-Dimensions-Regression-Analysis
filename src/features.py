"""Препроцессинг и производные признаки."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def add_vproxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    E4: производный геометрический признак.
    Vproxy ≈ L·H·W — прокси объёма тела.
    Используем Length3 (полная длина), Height, Width.
    """
    df = df.copy()
    df["Vproxy"] = df["Length3"] * df["Height"] * df["Width"]
    return df


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, categorical_cols),
    ])