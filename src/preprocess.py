"""Data preparation utilities for the FraudShield project.

The functions in this module keep training and dashboard transformations identical.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "isFraud"
RAW_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

# Account identifiers and the flagging rule are intentionally excluded. In this
# synthetic source they can encourage memorization or reveal a pre-existing rule
# instead of teaching a transaction-risk model to generalize.
DROPPED_COLUMNS = ["nameOrig", "nameDest", "isFlaggedFraud", TARGET_COLUMN]
RAW_TRANSACTION_FEATURES = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]

BASE_NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
BASE_CATEGORICAL_FEATURES = ["type"]
BASE_MODEL_FEATURES = BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + [
    "amount_log1p",
    "origin_balance_delta",
    "destination_balance_delta",
    "hour_of_day",
    "day_index",
    "is_cashout_or_transfer",
]
CATEGORICAL_FEATURES = BASE_CATEGORICAL_FEATURES + ["amount_bucket"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_raw_data(csv_path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load the raw PaySim CSV with a predictable schema."""
    return pd.read_csv(csv_path, nrows=nrows, low_memory=False)


def create_reproducible_sample(
    csv_path: str | Path,
    output_path: str | Path,
    sample_fraction: float = 0.08,
    random_state: int = 42,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Create a uniform, deterministic row sample without altering class prevalence.

    Sampling is performed independently within chunks using a seeded generator. The
    output is a real subset of PaySim, not a synthetic or oversampled training file.
    """
    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be in the interval (0, 1].")

    source = Path(csv_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)
    sampled_parts: list[pd.DataFrame] = []

    for chunk in pd.read_csv(source, chunksize=chunksize, low_memory=False):
        chunk_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        sampled_parts.append(chunk.sample(frac=sample_fraction, random_state=chunk_seed))

    sample = pd.concat(sampled_parts, ignore_index=True)
    sample = sample.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    sample.to_csv(destination, index=False)
    return sample


def _validate_raw_features(raw_df: pd.DataFrame) -> None:
    missing = set(RAW_TRANSACTION_FEATURES).difference(raw_df.columns)
    if missing:
        raise ValueError(f"Missing required transaction fields: {sorted(missing)}")


def select_base_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Select original transaction fields for the unengineered baseline models."""
    _validate_raw_features(raw_df)
    result = raw_df[RAW_TRANSACTION_FEATURES].copy()
    for column in BASE_NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["type"] = result["type"].astype("string")
    return result[BASE_MODEL_FEATURES]


def engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Add a small, interpretable set of features for the final model.

    The function accepts dashboard input or training data and returns only columns
    required by the preprocessing pipeline. Missing numeric values are deliberately
    preserved for later median imputation within the pipeline.
    """
    _validate_raw_features(raw_df)
    data = select_base_features(raw_df)
    result = data.copy()
    result["amount_log1p"] = np.log1p(result["amount"].clip(lower=0))
    result["origin_balance_delta"] = result["oldbalanceOrg"] - result["newbalanceOrig"]
    result["destination_balance_delta"] = result["newbalanceDest"] - result["oldbalanceDest"]
    result["hour_of_day"] = result["step"] % 24
    result["day_index"] = result["step"] // 24
    result["is_cashout_or_transfer"] = result["type"].isin(["CASH_OUT", "TRANSFER"]).astype(int)
    result["amount_bucket"] = pd.cut(
        result["amount"],
        bins=[-np.inf, 1_000, 10_000, 100_000, np.inf],
        labels=["under_1k", "1k_to_10k", "10k_to_100k", "over_100k"],
    ).astype("string")
    return result[MODEL_FEATURES]


def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_baseline_preprocessor() -> ColumnTransformer:
    """Build preprocessing for models trained on original transaction fields."""
    return _build_preprocessor(BASE_NUMERIC_FEATURES, BASE_CATEGORICAL_FEATURES)


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing for the final engineered-feature model."""
    return _build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)


def make_dashboard_record(
    step: int,
    transaction_type: str,
    amount: float,
    oldbalance_org: float,
    newbalance_orig: float,
    oldbalance_dest: float,
    newbalance_dest: float,
) -> pd.DataFrame:
    """Create one raw transaction record from the Streamlit form values."""
    return pd.DataFrame(
        [
            {
                "step": step,
                "type": transaction_type,
                "amount": amount,
                "oldbalanceOrg": oldbalance_org,
                "newbalanceOrig": newbalance_orig,
                "oldbalanceDest": oldbalance_dest,
                "newbalanceDest": newbalance_dest,
            }
        ]
    )
