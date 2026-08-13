"""Lightweight end-to-end validation for the saved FraudShield model artifact."""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from preprocess import make_dashboard_record


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.pkl"


def main() -> None:
    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])

    low_risk = make_dashboard_record(
        step=240,
        transaction_type="TRANSFER",
        amount=150_000.0,
        oldbalance_org=180_000.0,
        newbalance_orig=30_000.0,
        oldbalance_dest=10_000.0,
        newbalance_dest=160_000.0,
    )
    high_risk = make_dashboard_record(
        step=240,
        transaction_type="TRANSFER",
        amount=1_000_000.0,
        oldbalance_org=1_000_000.0,
        newbalance_orig=0.0,
        oldbalance_dest=0.0,
        newbalance_dest=0.0,
    )
    low_probability = float(pipeline.predict_proba(low_risk)[:, 1][0])
    high_probability = float(pipeline.predict_proba(high_risk)[:, 1][0])

    assert 0.0 <= low_probability <= 1.0
    assert 0.0 <= high_probability <= 1.0
    assert high_probability > low_probability, "High-signal case should score above low-risk example."
    assert high_probability >= threshold, "High-signal case should cross deployed high-risk threshold."

    print(
        json.dumps(
            {
                "model_loaded": True,
                "threshold": threshold,
                "low_risk_probability": low_probability,
                "high_risk_probability": high_probability,
                "assertions": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
