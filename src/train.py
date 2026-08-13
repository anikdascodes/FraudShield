"""Train and evaluate FraudShield baseline models without data leakage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FunctionTransformer, Pipeline

from preprocess import TARGET_COLUMN, build_baseline_preprocessor, load_raw_data, select_base_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_sample.csv"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"


def build_model_pipeline(classifier: BaseEstimator) -> Pipeline:
    """Combine feature engineering, preprocessing, and classifier in one pipeline."""
    return Pipeline(
        steps=[
            ("feature_selection", FunctionTransformer(select_base_features, validate=False)),
            ("preprocessing", build_baseline_preprocessor()),
            ("classifier", classifier),
        ]
    )


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.50) -> dict:
    """Calculate fraud-relevant performance metrics at an explicit probability threshold."""
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    }


def plot_confusion_matrices(results: dict) -> None:
    """Create a side-by-side visual check of baseline classification errors."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(1, len(results), figsize=(11, 4.6))
    if len(results) == 1:
        axes = [axes]

    for axis, (model_name, metrics) in zip(axes, results.items()):
        cm = metrics["confusion_matrix"]
        matrix = np.array([[cm["true_negative"], cm["false_positive"]], [cm["false_negative"], cm["true_positive"]]])
        sns.heatmap(matrix, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axis, square=True)
        axis.set_title(f"{model_name.replace('_', ' ').title()}\nThreshold = {metrics['threshold']:.2f}")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticklabels(["Non-fraud", "Fraud"])
        axis.set_yticklabels(["Non-fraud", "Fraud"], rotation=0)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "baseline_confusion_matrices.png", dpi=180)
    plt.close(figure)


def format_console_table(results: dict) -> str:
    """Render an easily readable summary for command-line validation."""
    lines = ["Model                 Precision  Recall  F1-score  ROC-AUC"]
    for name, metric in results.items():
        lines.append(
            f"{name:20}  {metric['precision']:.4f}     {metric['recall']:.4f}  {metric['f1_score']:.4f}    {metric['roc_auc']:.4f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FraudShield baseline fraud-detection models.")
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()

    df = load_raw_data(args.sample_path)
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=42,
    )

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1_000,
            solver="liblinear",
            random_state=42,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=18,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results: dict[str, dict] = {}
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    for name, classifier in models.items():
        print(f"Training {name} ...", flush=True)
        pipeline = build_model_pipeline(classifier)
        pipeline.fit(x_train, y_train)
        results[name] = evaluate_model(pipeline, x_test, y_test, threshold=0.50)

    payload = {
        "dataset": {
            "sample_rows": int(len(df)),
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "train_fraud_count": int(y_train.sum()),
            "test_fraud_count": int(y_test.sum()),
            "random_state": 42,
            "stratified_split": True,
        },
        "models": results,
    }
    with (METRIC_DIR / "baseline_model_results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    plot_confusion_matrices(results)
    print("\n" + format_console_table(results))
    print(f"\nSaved metrics to {METRIC_DIR / 'baseline_model_results.json'}")


if __name__ == "__main__":
    main()
