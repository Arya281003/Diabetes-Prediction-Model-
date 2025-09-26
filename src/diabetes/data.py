from __future__ import annotations

import io
import os
from typing import Tuple

import numpy as np
import pandas as pd
import requests


PUBLIC_DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"


def _download_public_dataset() -> pd.DataFrame:
    response = requests.get(PUBLIC_DATA_URL, timeout=30)
    response.raise_for_status()
    # UCI ML dataset doesn't have headers, so we specify them
    column_names = [
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
    ]
    return pd.read_csv(io.StringIO(response.text), names=column_names)


def load_diabetes_data(path: str | None = None) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load Pima Indians Diabetes dataset.

    If a CSV path is provided and exists, it is used. Otherwise attempts to read
    from data/diabetes.csv. If still missing, downloads a public copy.

    Returns (X, y) where X excludes the target column 'Outcome'.
    """
    candidates = []
    if path:
        candidates.append(path)
    candidates.append(os.path.join("data", "diabetes.csv"))

    df: pd.DataFrame | None = None
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            # Try to read with headers first, then without if that fails
            try:
                df = pd.read_csv(candidate)
                # Check if first row looks like headers (contains text)
                if not df.iloc[0, 0].dtype.kind in 'biufc':  # not numeric
                    pass  # has headers, good
                else:
                    # No headers, add them
                    column_names = [
                        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
                    ]
                    df = pd.read_csv(candidate, names=column_names)
            except:
                # Fallback: read without headers
                column_names = [
                    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
                ]
                df = pd.read_csv(candidate, names=column_names)
            break

    if df is None:
        df = _download_public_dataset()

    if "Outcome" not in df.columns:
        raise ValueError("Dataset must include 'Outcome' column")

    # Columns where zeros are physiologically invalid → treat as missing
    invalid_zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in invalid_zero_cols:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan)

    # Simple median imputation
    df[invalid_zero_cols] = df[invalid_zero_cols].fillna(df[invalid_zero_cols].median())

    y = df["Outcome"].astype(int)
    X = df.drop(columns=["Outcome"]).copy()
    return X, y

