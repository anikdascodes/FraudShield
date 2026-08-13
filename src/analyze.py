"""Generate validated EDA outputs for the FraudShield project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocess import TARGET_COLUMN, create_reproducible_sample, load_raw_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_sample.csv"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"


def prepare_dataset(raw_path: Path, sample_path: Path, sample_fraction: float, force: bool) -> pd.DataFrame:
    """Return the stored reproducible subset, creating it when necessary."""
    if force or not sample_path.exists():
        return create_reproducible_sample(
            csv_path=raw_path,
            output_path=sample_path,
            sample_fraction=sample_fraction,
            random_state=42,
        )
    return load_raw_data(sample_path)


def save_figures(df: pd.DataFrame) -> None:
    """Write three requested, readable EDA charts."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    class_counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(["Non-fraud", "Fraud"], class_counts.values, color=["#4C78A8", "#E45756"])
    ax.set_title("Transaction Class Counts")
    ax.set_ylabel("Number of transactions")
    for bar, value in zip(bars, class_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fraud_class_counts.png", dpi=180)
    plt.close(fig)

    plot_df = df[["amount", TARGET_COLUMN]].copy()
    plot_df["log_amount"] = np.log1p(plot_df["amount"].clip(lower=0))
    plot_df["class"] = plot_df[TARGET_COLUMN].map({0: "Non-fraud", 1: "Fraud"})
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.histplot(
        data=plot_df,
        x="log_amount",
        hue="class",
        bins=50,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
        palette={"Non-fraud": "#4C78A8", "Fraud": "#E45756"},
        ax=ax,
    )
    ax.set_title("Transaction Amount Distribution by Class")
    ax.set_xlabel("log(1 + transaction amount)")
    ax.set_ylabel("Density")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "transaction_amount_distribution.png", dpi=180)
    plt.close(fig)

    type_summary = (
        df.groupby("type", observed=False)[TARGET_COLUMN]
        .agg(transaction_count="size", fraud_rate="mean")
        .reset_index()
        .sort_values("fraud_rate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.25))
    sns.barplot(data=type_summary, x="type", y="fraud_rate", color="#F28E2B", ax=ax)
    ax.set_title("Fraud Rate by Transaction Type")
    ax.set_xlabel("Transaction type")
    ax.set_ylabel("Fraud rate")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.1%}")
    ax.tick_params(axis="x", rotation=20)
    for index, row in type_summary.reset_index(drop=True).iterrows():
        ax.text(index, row["fraud_rate"], f"{row['fraud_rate']:.2%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fraud_rate_by_type.png", dpi=180)
    plt.close(fig)


def profile_dataset(df: pd.DataFrame, sample_fraction: float) -> dict:
    """Return data-quality and class-balance diagnostics for the EDA report."""
    type_summary = (
        df.groupby("type", observed=False)[TARGET_COLUMN]
        .agg(transaction_count="size", fraud_count="sum", fraud_rate="mean")
        .sort_values("fraud_rate", ascending=False)
        .reset_index()
    )
    return {
        "analysis_dataset": "deterministic uniform PaySim subset",
        "sample_fraction_of_raw_dataset": sample_fraction,
        "sample_random_state": 42,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "data_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_values": {column: int(count) for column, count in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "fraud_count": int(df[TARGET_COLUMN].sum()),
        "non_fraud_count": int((df[TARGET_COLUMN] == 0).sum()),
        "fraud_rate": float(df[TARGET_COLUMN].mean()),
        "amount_summary": {
            key: float(value)
            for key, value in df["amount"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).items()
        },
        "fraud_rate_by_type": type_summary.to_dict(orient="records"),
    }


def write_markdown_summary(profile: dict) -> None:
    """Write a concise human-readable EDA record alongside JSON metrics."""
    type_rows = "\n".join(
        f"| {row['type']} | {int(row['transaction_count']):,} | {int(row['fraud_count']):,} | {row['fraud_rate']:.3%} |"
        for row in profile["fraud_rate_by_type"]
    )
    missing_rows = "\n".join(
        f"| {column} | {count:,} |" for column, count in profile["missing_values"].items()
    )
    amount = profile["amount_summary"]
    text = f"""# FraudShield exploratory data analysis

The analysis uses a deterministic {profile['sample_fraction_of_raw_dataset']:.0%} uniform subset of the public PaySim source file, sampled with random state 42. The sample preserves the source distribution without oversampling and contains **{profile['rows']:,} rows** and **{profile['columns']} columns**.

## Data quality

| Check | Result |
|---|---:|
| Rows | {profile['rows']:,} |
| Columns | {profile['columns']} |
| Duplicate rows | {profile['duplicate_rows']:,} |
| Fraud transactions | {profile['fraud_count']:,} |
| Non-fraud transactions | {profile['non_fraud_count']:,} |
| Fraud prevalence | {profile['fraud_rate']:.3%} |

The target is severely imbalanced. Accuracy alone would therefore be misleading; later model selection emphasizes precision, recall, F1-score, and ROC-AUC.

### Missing values

| Column | Missing values |
|---|---:|
{missing_rows}

### Amount distribution

| Statistic | Amount |
|---|---:|
| Mean | {amount['mean']:,.2f} |
| Median | {amount['50%']:,.2f} |
| 90th percentile | {amount['90%']:,.2f} |
| 99th percentile | {amount['99%']:,.2f} |
| Maximum | {amount['max']:,.2f} |

### Fraud rate by transaction type

| Type | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|
{type_rows}

## Visual outputs

The figure directory contains `fraud_class_counts.png`, `transaction_amount_distribution.png`, and `fraud_rate_by_type.png`.
"""
    (METRIC_DIR / "eda_summary.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FraudShield exploratory analysis.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--sample-fraction", type=float, default=0.08)
    parser.add_argument("--force-resample", action="store_true")
    args = parser.parse_args()

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    df = prepare_dataset(args.raw_path, args.sample_path, args.sample_fraction, args.force_resample)
    profile = profile_dataset(df, args.sample_fraction)
    save_figures(df)
    with (METRIC_DIR / "data_profile.json").open("w", encoding="utf-8") as handle:
        json.dump(profile, handle, indent=2)
    write_markdown_summary(profile)
    print(json.dumps({key: profile[key] for key in ("rows", "columns", "fraud_count", "fraud_rate", "duplicate_rows")}, indent=2))


if __name__ == "__main__":
    main()
