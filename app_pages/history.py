"""History page — filter, search, inspect, delete, and export analyzed articles."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import clear_history, delete_history_item, fetch_history, predict_text
from st_helpers import get_model_bundle, highlights_to_markdown

st.title("Prediction history", anchor=False)
st.caption("Browse previously analyzed articles, inspect full explanations, or export results as CSV.")

bundle = get_model_bundle()


@st.dialog("Article analysis details", width="large")
def _inspect_dialog(row: dict) -> None:
    res = predict_text(bundle, row["text"])
    st.markdown(
        f"**Stored verdict:** `{row['label']}` ({row['conf']}%) · **Checked:** `{row['ts']}`"
    )
    st.info(res["reason"], title="Why this score", icon=":material/info:")
    c1, c2 = st.columns(2)
    c1.metric("Fake probability", f"{res['pf']}%", border=True, height="stretch")
    c2.metric("Real probability", f"{res['pr']}%", border=True, height="stretch")
    st.markdown("**Analyzed text** (:red-background[Fake-leaning] · :green-background[Real-leaning])")
    with st.container(border=True):
        st.markdown(highlights_to_markdown(res["highlights"]))
    if st.button("Delete this entry", icon=":material/delete:", key="dialog_delete_btn"):
        delete_history_item(int(row["id"]))
        st.rerun()


@st.dialog("Clear all prediction history?")
def _confirm_clear_dialog() -> None:
    st.write("This permanently deletes every saved entry in `history.db`.")
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Cancel", key="cancel_clear_btn"):
            st.rerun()
        if st.button("Clear all", type="primary", icon=":material/delete:", key="confirm_clear_btn"):
            clear_history()
            st.rerun()


with st.container(horizontal=True, vertical_alignment="bottom"):
    verdict_choice = st.segmented_control(
        "Verdict filter",
        ["All", "REAL", "FAKE", "UNCERTAIN"],
        default="All",
        required=True,
        key="history_filter",
        bind="query-params",
    )
    search_query = st.text_input(
        "Search saved articles",
        type="search",
        placeholder="Filter by keyword...",
        key="history_search",
    )

verdict_filter = "" if verdict_choice == "All" else str(verdict_choice)
rows = fetch_history(verdict_filter=verdict_filter, query=search_query)

if rows:
    df = pd.DataFrame(rows)
    csv_bytes = df[["id", "label", "conf", "ts", "text"]].to_csv(index=False).encode("utf-8")

    with st.container(horizontal=True, horizontal_alignment="right"):
        st.download_button(
            "Export CSV",
            data=csv_bytes,
            file_name="history.csv",
            mime="text/csv",
            icon=":material/download:",
            key="export_csv_btn",
        )
        if st.button("Clear all", icon=":material/delete:", key="open_clear_dialog_btn"):
            _confirm_clear_dialog()

    display_df = df.copy()
    display_df["snippet"] = display_df["text"].str.replace(r"\s+", " ", regex=True).str.slice(0, 100)
    display_df["inspect"] = ":material/visibility: Inspect"

    st.dataframe(
        display_df[["id", "snippet", "label", "conf", "ts", "inspect"]],
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("#", width="small"),
            "snippet": st.column_config.TextColumn("News snippet", width="large"),
            "label": st.column_config.TextColumn("Result", width="small"),
            "conf": st.column_config.ProgressColumn(
                "Confidence", min_value=0, max_value=100, format="%.1f%%"
            ),
            "ts": st.column_config.TextColumn("Date"),
            "inspect": st.column_config.ButtonColumn(
                "Action", key="inspect_history_btn", type="secondary"
            ),
        },
        alt="History of analyzed news articles with verdict and confidence scores",
    )

    clicked = st.session_state.get("inspect_history_btn")
    if clicked is not None:
        row_idx = int(clicked.row)
        if 0 <= row_idx < len(rows):
            _inspect_dialog(rows[row_idx])
else:
    st.info(
        "No matching history entries found. Analyze an article on the Analyze page first.",
        icon=":material/info:",
    )
