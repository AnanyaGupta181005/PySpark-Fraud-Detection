"""Reusable metric card rendering components."""

import streamlit as st

from app.utils.helpers import format_number, styled_metric_card


def render_metric_row(metrics: dict) -> None:
    """Render 4-column row of top-line metrics (accuracy, precision, recall, F1)."""
    col1, col2, col3, col4 = st.columns(4)
    cards = [
        (col1, "Accuracy", metrics.get("accuracy", 0.0), "#3498db"),
        (col2, "Weighted Precision", metrics.get("weightedPrecision", 0.0), "#9b59b6"),
        (col3, "Weighted Recall", metrics.get("weightedRecall", 0.0), "#1abc9c"),
        (col4, "F1 Score", metrics.get("f1", 0.0), "#f39c12"),
    ]
    for col, label, value, color in cards:
        with col:
            st.markdown(
                styled_metric_card(label, format_number(value), color),
                unsafe_allow_html=True,
            )


def render_fraud_metrics(metrics: dict) -> None:
    """Render 3-column row of fraud-specific metrics in red."""
    col1, col2, col3 = st.columns(3)
    cards = [
        (col1, "Fraud Precision", metrics.get("fraud_precision", 0.0)),
        (col2, "Fraud Recall", metrics.get("fraud_recall", 0.0)),
        (col3, "Fraud F1", metrics.get("fraud_f1", 0.0)),
    ]
    for col, label, value in cards:
        with col:
            st.markdown(
                styled_metric_card(label, format_number(value), "#e74c3c"),
                unsafe_allow_html=True,
            )


def render_auc_card(metrics: dict) -> None:
    """Render a single AUC-ROC card."""
    auc = metrics.get("auc_roc", 0.0)
    st.markdown(
        styled_metric_card("AUC-ROC", f"{auc:.4f}", "#2ecc71"),
        unsafe_allow_html=True,
    )
