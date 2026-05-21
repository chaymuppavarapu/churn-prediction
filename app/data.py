from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS: List[str] = [
    "session_count",
    "last_active_days",
    "avg_session_time",
    "purchase_frequency",
    "support_tickets",
]

TARGET_COLUMN = "churn_label"
REQUIRED_COLUMNS = ["user_id", *FEATURE_COLUMNS, TARGET_COLUMN]


@dataclass
class DataBundle:
    data: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def create_synthetic_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic churn data with realistic behavioral patterns."""
    rng = np.random.default_rng(seed)

    session_count = rng.poisson(lam=8, size=n_samples).clip(0, 40)
    last_active_days = rng.integers(low=0, high=60, size=n_samples)
    avg_session_time = rng.normal(loc=12.0, scale=4.0, size=n_samples).clip(1, 60)
    purchase_frequency = rng.gamma(shape=2.0, scale=1.5, size=n_samples).clip(0, 15)
    support_tickets = rng.poisson(lam=1.8, size=n_samples).clip(0, 20)

    # Churn score: inactivity/support tickets increase churn, engagement lowers churn.
    score = (
        -0.10 * session_count
        + 0.09 * last_active_days
        - 0.06 * avg_session_time
        - 0.12 * purchase_frequency
        + 0.18 * support_tickets
        + rng.normal(0, 0.9, size=n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-score))
    churn_label = (churn_prob > 0.50).astype(int)

    df = pd.DataFrame(
        {
            "user_id": [f"user_{i:05d}" for i in range(n_samples)],
            "session_count": session_count,
            "last_active_days": last_active_days,
            "avg_session_time": avg_session_time,
            "purchase_frequency": purchase_frequency,
            "support_tickets": support_tickets,
            "churn_label": churn_label,
        }
    )
    return df


def load_real_dataset(csv_path: str) -> pd.DataFrame:
    """Load real churn CSV, validate schema, coerce types, and fill missing values."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    cleaned = df[REQUIRED_COLUMNS].copy()
    for col in FEATURE_COLUMNS + [TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Keep rows with valid label, fill feature gaps with median.
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    for col in FEATURE_COLUMNS:
        cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].clip(0, 1).astype(int)
    cleaned["user_id"] = cleaned["user_id"].astype(str)
    return cleaned


def load_training_dataset(seed: int = 42, data_path: str | None = None) -> pd.DataFrame:
    """Prefer real dataset from path/env var, fallback to synthetic."""
    source_path = data_path or os.getenv("CHURN_DATA_PATH")
    if source_path:
        return load_real_dataset(source_path)
    return create_synthetic_dataset(seed=seed)


def preprocess_data(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> DataBundle:
    """Normalize features and split into train/test sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return DataBundle(
        data=df,
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        scaler=scaler,
    )


def transform_single_user(scaler: StandardScaler, user_row: dict) -> np.ndarray:
    """Scale a single user feature row for inference."""
    row = np.array([[user_row[col] for col in FEATURE_COLUMNS]], dtype=float)
    return scaler.transform(row)
