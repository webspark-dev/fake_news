"""TruthLens AI — Streamlit multipage entrypoint."""
from __future__ import annotations

import streamlit as st

st.set_page_config(layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/analyze.py",
            title="Analyze — TruthLens AI",
            icon=":material/fact_check:",
            help=(
                "Analyze a news headline or article, inspect confidence scores, "
                "and view real-leaning vs fake-leaning term highlights."
            ),
        ),
        st.Page(
            "app_pages/dashboard.py",
            title="Dashboard — TruthLens AI",
            icon=":material/analytics:",
            help=(
                "View total checked articles, verdict distribution, daily activity, "
                "and the ISOT test confusion matrix."
            ),
        ),
        st.Page(
            "app_pages/history.py",
            title="History — TruthLens AI",
            icon=":material/history:",
            help=(
                "Search and filter previously analyzed articles, inspect saved breakdowns, "
                "or export history to CSV."
            ),
        ),
    ],
    position="top",
)

page.run()
