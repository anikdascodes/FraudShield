"""Streamlit dashboard for FraudShield payment-fraud risk prediction."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.preprocess import make_dashboard_record


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.pkl"
TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_model_bundle() -> dict:
    """Load the model bundle once per dashboard session."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The saved model is missing. Run `python3 src/finalize_model.py` before starting the dashboard."
        )
    return joblib.load(MODEL_PATH)


def risk_band(probability: float, high_risk_threshold: float) -> tuple[str, str]:
    """Convert a probability to a practical triage recommendation."""
    medium_risk_threshold = min(0.20, high_risk_threshold * 0.60)
    if probability >= high_risk_threshold:
        return "High risk — potential fraud", "error"
    if probability >= medium_risk_threshold:
        return "Medium risk — manual review recommended", "warning"
    return "Low risk", "success"


def risk_context(transaction: pd.DataFrame) -> list[str]:
    """Provide transparent input-based context; it is not causal model explanation."""
    record = transaction.iloc[0]
    notes: list[str] = []
    if record["type"] in {"TRANSFER", "CASH_OUT"}:
        notes.append(f"The transaction type is **{record['type']}**, a category that warrants closer review in the training data.")
    if record["amount"] >= 100_000:
        notes.append("The transaction amount exceeds 100,000, making amount-related controls relevant.")
    if record["oldbalanceOrg"] > 0 and record["newbalanceOrig"] == 0:
        notes.append("The supplied origin balance is fully depleted after the transaction.")
    if not notes:
        notes.append("No single high-signal input pattern was detected by the simple dashboard checks; use the probability alongside normal controls.")
    return notes


def show_prediction(bundle: dict, transaction: pd.DataFrame) -> None:
    """Run one model prediction and render triage guidance."""
    probability = float(bundle["pipeline"].predict_proba(transaction)[:, 1][0])
    threshold = float(bundle["threshold"])
    label, message_type = risk_band(probability, threshold)

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.metric("Predicted fraud risk", f"{probability:.1%}")
        st.progress(int(round(probability * 100)))
    with right:
        if message_type == "error":
            st.error(label)
        elif message_type == "warning":
            st.warning(label)
        else:
            st.success(label)
        st.write(
            f"This transaction has a **{probability:.1%} predicted fraud risk**. "
            + ("Recommend manual review before processing." if probability >= min(0.20, threshold * 0.60) else "Proceed only with standard operational controls.")
        )

    st.subheader("Review context")
    st.caption("These are transparent input-based cues, not a causal explanation of the model.")
    for note in risk_context(transaction):
        st.write(note)
    with st.expander("Transaction sent to the model"):
        st.dataframe(transaction, use_container_width=True, hide_index=True)


def main() -> None:
    st.title("FraudShield: Payment Fraud Risk Predictor")
    st.write(
        "Enter a payment transaction to estimate fraud risk using the saved Random Forest pipeline. "
        "The dashboard is an educational triage aid and does not replace investigation or authorization controls."
    )

    try:
        bundle = load_model_bundle()
    except Exception as error:
        st.error(f"Unable to load the trained model: {error}")
        st.stop()

    with st.sidebar:
        st.header("Model information")
        st.write(f"**Model:** {bundle.get('model_name', 'Fraud model')}")
        st.write(f"**High-risk threshold:** {float(bundle['threshold']):.2f}")
        st.caption("The classification threshold was selected on a separate validation split, then assessed once on an untouched holdout set.")

    with st.form("transaction_form"):
        st.subheader("Transaction details")
        col1, col2, col3 = st.columns(3)
        with col1:
            step = st.number_input("Transaction step (hour)", min_value=0, max_value=10_000, value=240, step=1)
            transaction_type = st.selectbox("Transaction type", TRANSACTION_TYPES, index=4)
            amount = st.number_input("Transaction amount", min_value=0.0, value=150_000.0, step=1_000.0, format="%.2f")
        with col2:
            oldbalance_org = st.number_input("Origin balance before", min_value=0.0, value=180_000.0, step=1_000.0, format="%.2f")
            newbalance_orig = st.number_input("Origin balance after", min_value=0.0, value=30_000.0, step=1_000.0, format="%.2f")
        with col3:
            oldbalance_dest = st.number_input("Destination balance before", min_value=0.0, value=10_000.0, step=1_000.0, format="%.2f")
            newbalance_dest = st.number_input("Destination balance after", min_value=0.0, value=160_000.0, step=1_000.0, format="%.2f")
        submitted = st.form_submit_button("Check Transaction", type="primary", use_container_width=True)

    if submitted:
        transaction = make_dashboard_record(
            step=int(step),
            transaction_type=transaction_type,
            amount=float(amount),
            oldbalance_org=float(oldbalance_org),
            newbalance_orig=float(newbalance_orig),
            oldbalance_dest=float(oldbalance_dest),
            newbalance_dest=float(newbalance_dest),
        )
        show_prediction(bundle, transaction)

    st.divider()
    st.caption(
        "Data source: PaySim synthetic financial transactions. Do not use this educational model for live payment decisions or as evidence of fraud."
    )


if __name__ == "__main__":
    main()
