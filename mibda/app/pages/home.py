"""Home page: hero section, EDA dashboard, metric cards."""

from pathlib import Path

import streamlit as st

from app.components.metrics_cards import render_fraud_metrics, render_metric_row
from config.settings import EDA_CHARTS_DIR, METRICS_PATH
from src.evaluate import load_metrics


def render() -> None:
    st.markdown(
        """
        <div style="padding: 30px 0 20px 0;">
            <h1 style="margin: 0; color: #2c3e50;">🔍 Fraud Detection System</h1>
            <p style="font-size: 17px; color: #6c757d; margin-top: 8px;">
                Real-time mobile money fraud detection powered by PySpark and Random Forest
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    if not Path(METRICS_PATH).exists():
        st.warning(
            "No trained model metrics found. Run `python -m scripts.run_training` first."
        )
        return

    metrics = load_metrics(str(METRICS_PATH))

    st.subheader("📈 Model Performance")
    render_metric_row(metrics)

    st.subheader("🎯 Fraud-Specific Metrics")
    render_fraud_metrics(metrics)

    st.markdown("---")
    st.subheader("📊 Exploratory Data Analysis")

    chart_dir = Path(EDA_CHARTS_DIR)
    if chart_dir.exists():
        chart_files = sorted(chart_dir.glob("*.png"))
    else:
        chart_files = []

    if not chart_files:
        st.info("EDA charts not generated yet. Run `python -m scripts.run_eda` to create them.")
    else:
        cols = st.columns(2)
        for idx, chart_path in enumerate(chart_files):
            with cols[idx % 2]:
                st.image(str(chart_path), use_container_width=True)

    st.markdown("---")
    st.subheader("🚀 Quick Start")
    st.markdown(
        """
        - **Predict** — Upload a CSV of transactions or enter one manually to score it.
        - **Results** — Inspect the full confusion matrix, classification report, and AUC.
        - **About** — Read how the model was built and trained.
        """
    )
