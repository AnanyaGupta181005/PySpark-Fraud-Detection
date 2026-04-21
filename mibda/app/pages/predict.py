"""Predict page: batch CSV upload and single transaction form."""

import pandas as pd
import streamlit as st

from app.components.prediction_display import show_result
from app.utils.helpers import format_count, format_number
from app.utils.spark_predictor import predict_batch, predict_single
from config.settings import TRANSACTION_TYPES


def _highlight_fraud(row: pd.Series) -> list[str]:
    color = "background-color: #ffebee; color: #c62828; font-weight: 600;" if row.get("prediction") == 1 else ""
    return [color] * len(row)


def _render_batch_tab() -> None:
    st.markdown("#### Upload a CSV of transactions")
    st.caption(
        "Expected columns: step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, "
        "nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud"
    )

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="batch_upload")
    if uploaded is None:
        return

    with st.spinner("Scoring transactions with Spark..."):
        predictions_df = predict_batch(uploaded)

    st.session_state.predictions_df = predictions_df
    st.session_state.batch_file_name = uploaded.name

    total = len(predictions_df)
    fraud_count = int((predictions_df["prediction"] == 1).sum())
    fraud_rate = fraud_count / total if total else 0.0

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", format_count(total))
    col2.metric("Flagged as Fraud", format_count(fraud_count))
    col3.metric("Fraud Rate", format_number(fraud_rate))

    st.markdown("#### Prediction Results")
    styled = predictions_df.style.apply(_highlight_fraud, axis=1).format(
        {"amount": "{:,.2f}", "fraud_probability": "{:.4f}"}
    )
    st.dataframe(styled, use_container_width=True, height=420)

    csv_bytes = predictions_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download results as CSV",
        data=csv_bytes,
        file_name=f"predictions_{uploaded.name}",
        mime="text/csv",
        use_container_width=True,
    )


def _render_single_tab() -> None:
    st.markdown("#### Score a single transaction")

    with st.form("single_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            tx_type = st.selectbox("Transaction Type", TRANSACTION_TYPES, index=4)
            amount = st.number_input("Amount", min_value=0.0, value=10000.0, step=100.0, format="%.2f")
            step = st.number_input("Step (hour)", min_value=1, max_value=744, value=1)
            old_orig = st.number_input("Old Balance (Sender)", min_value=0.0, value=50000.0, format="%.2f")
        with col2:
            new_orig = st.number_input("New Balance (Sender)", min_value=0.0, value=40000.0, format="%.2f")
            old_dest = st.number_input("Old Balance (Receiver)", min_value=0.0, value=0.0, format="%.2f")
            new_dest = st.number_input("New Balance (Receiver)", min_value=0.0, value=0.0, format="%.2f")

        submitted = st.form_submit_button("🔍 Predict", use_container_width=True, type="primary")

    if submitted:
        transaction = {
            "step": step,
            "type": tx_type,
            "amount": amount,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
        }
        with st.spinner("Running prediction..."):
            prediction, fraud_prob = predict_single(transaction)
        show_result(prediction, fraud_prob)


def render() -> None:
    st.title("🔍 Predict Fraud")
    st.caption("Run the trained Random Forest against new transactions — batch or single.")
    st.markdown("---")

    tab_batch, tab_single = st.tabs(["📂 Batch (CSV)", "✏️ Single Transaction"])
    with tab_batch:
        _render_batch_tab()
    with tab_single:
        _render_single_tab()
