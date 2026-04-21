"""Streamlit entry point: page config, session state init, routing."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st

from config.settings import PAGE_ICON, PAGE_TITLE

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.components.sidebar import render_sidebar
from app.pages import about, home, predict, results

PAGE_RENDERERS = {
    "Home": home.render,
    "Predict": predict.render,
    "Results": results.render,
    "About": about.render,
}


def _init_session_state() -> None:
    defaults = {
        "current_page": "Home",
        "predictions_df": None,
        "batch_file_name": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    _init_session_state()
    selected = render_sidebar()
    renderer = PAGE_RENDERERS.get(selected, home.render)
    renderer()


if __name__ == "__main__":
    main()
else:
    main()
