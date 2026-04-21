"""Color-coded prediction result display (green=normal, red=fraud)."""

import streamlit as st

from app.utils.helpers import format_number


def show_result(prediction: int, fraud_probability: float) -> None:
    """Display a prediction result with color-coded success/error box."""
    if prediction == 1:
        st.error(
            f"### 🚨 FRAUD DETECTED\n\n"
            f"**Fraud probability:** {format_number(fraud_probability, decimals=2)}\n\n"
            f"This transaction shows patterns consistent with fraud. "
            f"Flag for manual review immediately."
        )
    else:
        st.success(
            f"### ✅ Normal Transaction\n\n"
            f"**Fraud probability:** {format_number(fraud_probability, decimals=2)}\n\n"
            f"This transaction appears legitimate based on the model."
        )

    st.progress(min(max(fraud_probability, 0.0), 1.0))
