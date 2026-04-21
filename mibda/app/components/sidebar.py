"""Sidebar navigation component."""

import streamlit as st

PAGES = [
    ("Home", "🏠"),
    ("Predict", "🔍"),
    ("Results", "📊"),
    ("About", "ℹ️"),
]


def render_sidebar() -> str:
    """Render sidebar navigation and return the currently selected page name."""
    with st.sidebar:
        st.markdown("## 🔍 Fraud Detection")
        st.markdown("---")

        for name, icon in PAGES:
            if st.button(
                f"{icon}  {name}",
                key=f"nav_{name}",
                use_container_width=True,
                type="primary" if st.session_state.current_page == name else "secondary",
            ):
                st.session_state.current_page = name
                st.rerun()

        st.markdown("---")
        st.caption("PaySim · PySpark · Random Forest")
        st.caption("Built for laptop-scale big data")

    return st.session_state.current_page
