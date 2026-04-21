"""Results page: model performance dashboard, confusion matrix, metrics."""

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from app.components.metrics_cards import render_auc_card, render_fraud_metrics, render_metric_row
from config.settings import METRICS_PATH
from src.evaluate import load_metrics


def _confusion_matrix_figure(matrix: list[list[int]]) -> go.Figure:
    labels = ["Normal", "Fraud"]
    z = matrix
    text = [[f"{val:,}" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=[f"Predicted {lbl}" for lbl in labels],
            y=[f"Actual {lbl}" for lbl in labels],
            text=text,
            texttemplate="%{text}",
            textfont={"size": 18, "color": "white"},
            colorscale=[[0, "#2c3e50"], [1, "#e74c3c"]],
            showscale=True,
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        title_font_size=18,
        height=450,
        margin=dict(l=60, r=40, t=60, b=40),
    )
    return fig


def render() -> None:
    st.title("📊 Model Results")
    st.caption("Evaluation metrics from the most recent training run.")
    st.markdown("---")

    if not Path(METRICS_PATH).exists():
        st.warning(
            "No metrics found. Run `python -m scripts.run_training` to train the model first."
        )
        return

    metrics = load_metrics(str(METRICS_PATH))

    st.subheader("Overall Performance")
    render_metric_row(metrics)

    st.markdown("")
    st.subheader("Fraud-Specific Metrics")
    render_fraud_metrics(metrics)

    st.markdown("")
    col_auc, col_spacer = st.columns([1, 2])
    with col_auc:
        render_auc_card(metrics)

    st.markdown("---")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        cm = metrics.get("confusion_matrix")
        if cm:
            st.plotly_chart(_confusion_matrix_figure(cm), use_container_width=True)

    with col_right:
        st.markdown("#### Classification Report")
        report = metrics.get("classification_report", "")
        if report:
            st.code(report, language="text")
        else:
            st.info("No classification report available.")

    st.markdown("---")
    st.markdown(
        "**Why these metrics matter:** With only ~0.13% of transactions being fraud, "
        "accuracy alone is misleading. Fraud recall (how many frauds we catch) and fraud "
        "precision (how few false alarms we raise) are the numbers that actually matter."
    )
