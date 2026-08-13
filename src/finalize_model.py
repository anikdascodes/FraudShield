"""Tune, validate, and save the final FraudShield fraud-risk model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FunctionTransformer, Pipeline

from preprocess import TARGET_COLUMN, build_preprocessor, engineer_features, load_raw_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "processed" / "paysim_sample.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.pkl"
METRIC_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"


def build_final_pipeline(parameters: dict) -> Pipeline:
    """Build a deployable engineered-feature Random Forest pipeline."""
    classifier = RandomForestClassifier(
        **parameters,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(engineer_features, validate=False)),
            ("preprocessing", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def evaluate_at_threshold(model: Pipeline, x_data: pd.DataFrame, y_true: pd.Series, threshold: float) -> dict:
    """Calculate decision metrics and error counts at a specified threshold."""
    probabilities = model.predict_proba(x_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp), "false_negative": int(fn), "true_positive": int(tp)},
    }


def plot_threshold_comparison(threshold_results: list[dict]) -> None:
    """Plot the validation precision-recall-F1 trade-off across tested thresholds."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    chart = pd.DataFrame(threshold_results)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for metric, label, color in [
        ("precision", "Precision", "#4C78A8"),
        ("recall", "Recall", "#E45756"),
        ("f1_score", "F1-score", "#59A14F"),
    ]:
        ax.plot(chart["threshold"], chart[metric], marker="o", linewidth=2, label=label, color=color)
    ax.set_title("Validation Threshold Trade-off")
    ax.set_xlabel("Fraud-probability threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "threshold_precision_recall_f1.png", dpi=180)
    plt.close(fig)


def plot_final_confusion_matrix(test_metrics: dict) -> None:
    """Plot the final model's untouched-holdout classification errors."""
    cm = test_metrics["confusion_matrix"]
    matrix = np.array([[cm["true_negative"], cm["false_positive"]], [cm["false_negative"], cm["true_positive"]]])
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    sns.heatmap(matrix, annot=True, fmt=",d", cmap="Oranges", cbar=False, square=True, ax=ax)
    ax.set_title(f"Final Random Forest: Holdout Results\nThreshold = {test_metrics['threshold']:.2f}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_xticklabels(["Non-fraud", "Fraud"])
    ax.set_yticklabels(["Non-fraud", "Fraud"], rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_confusion_matrix.png", dpi=180)
    plt.close(fig)


def choose_best_candidate(candidate_results: list[dict]) -> dict:
    """Choose the highest validation F1, breaking ties in favor of recall then precision."""
    return max(
        candidate_results,
        key=lambda result: (result["validation_metrics"]["f1_score"], result["validation_metrics"]["recall"], result["validation_metrics"]["precision"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and save the final FraudShield model.")
    parser.add_argument("--sample-path", type=Path, default=DEFAULT_SAMPLE_PATH)
    args = parser.parse_args()

    df = load_raw_data(args.sample_path)
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=42
    )
    x_fit, x_validation, y_fit, y_validation = train_test_split(
        x_train, y_train, test_size=0.20, stratify=y_train, random_state=42
    )

    candidates = [
        {"n_estimators": 100, "max_depth": 16, "min_samples_split": 10},
        {"n_estimators": 140, "max_depth": 20, "min_samples_split": 8},
        {"n_estimators": 180, "max_depth": 24, "min_samples_split": 5},
    ]
    candidate_results: list[dict] = []
    for number, parameters in enumerate(candidates, start=1):
        print(f"Tuning candidate {number}/{len(candidates)}: {parameters}", flush=True)
        candidate_model = build_final_pipeline(parameters)
        candidate_model.fit(x_fit, y_fit)
        metrics = evaluate_at_threshold(candidate_model, x_validation, y_validation, threshold=0.50)
        candidate_results.append({"parameters": parameters, "validation_metrics": metrics})

    best_candidate = choose_best_candidate(candidate_results)
    best_parameters = best_candidate["parameters"]
    print(f"Selected parameters: {best_parameters}", flush=True)

    threshold_model = build_final_pipeline(best_parameters)
    threshold_model.fit(x_fit, y_fit)
    threshold_results = [
        evaluate_at_threshold(threshold_model, x_validation, y_validation, threshold)
        for threshold in (0.30, 0.40, 0.50)
    ]
    selected_threshold_metrics = max(
        threshold_results,
        key=lambda metric: (metric["f1_score"], metric["recall"], metric["precision"]),
    )
    selected_threshold = selected_threshold_metrics["threshold"]

    print(f"Refitting final model on {len(x_train):,} training rows ...", flush=True)
    final_pipeline = build_final_pipeline(best_parameters)
    final_pipeline.fit(x_train, y_train)
    test_metrics = evaluate_at_threshold(final_pipeline, x_test, y_test, selected_threshold)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": final_pipeline,
        "threshold": selected_threshold,
        "model_name": "Tuned Random Forest Classifier",
        "model_parameters": best_parameters,
        "feature_engineering": [
            "log1p transaction amount",
            "origin balance delta",
            "destination balance delta",
            "hour of day from step",
            "day index from step",
            "cash-out-or-transfer indicator",
            "transaction amount bucket",
        ],
        "training_metadata": {
            "sample_rows": int(len(df)),
            "training_rows": int(len(x_train)),
            "holdout_test_rows": int(len(x_test)),
            "test_fraud_count": int(y_test.sum()),
            "random_state": 42,
            "class_weight": "balanced",
            "threshold_selection": "validation F1-score, with recall and precision tie-breakers",
        },
    }
    joblib.dump(bundle, MODEL_PATH)

    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": {
            "sample_rows": int(len(df)),
            "fit_rows": int(len(x_fit)),
            "validation_rows": int(len(x_validation)),
            "test_rows": int(len(x_test)),
            "fit_fraud_count": int(y_fit.sum()),
            "validation_fraud_count": int(y_validation.sum()),
            "test_fraud_count": int(y_test.sum()),
            "random_state": 42,
            "split_strategy": "stratified 80/20 train-test followed by stratified 80/20 fit-validation within training",
        },
        "candidate_tuning_results": candidate_results,
        "selected_parameters": best_parameters,
        "validation_threshold_comparison": threshold_results,
        "selected_threshold": selected_threshold,
        "holdout_test_metrics": test_metrics,
    }
    with (METRIC_DIR / "final_model_results.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    plot_threshold_comparison(threshold_results)
    plot_final_confusion_matrix(test_metrics)

    print("\nFinal untouched-holdout metrics")
    print(json.dumps(test_metrics, indent=2))
    print(f"Saved deployable model bundle to {MODEL_PATH}")


if __name__ == "__main__":
    main()
