"""Dashboard page — aggregate prediction counts, charts, and model metrics."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import fetch_dashboard_stats
from st_helpers import get_model_bundle

st.title("Model and prediction dashboard", anchor=False)
st.caption("Live history statistics paired with test-set evaluation metrics from the trained classifier.")

bundle = get_model_bundle()
stats = fetch_dashboard_stats()
counts = stats["counts"]
acc = bundle["acc"]
cm = bundle["cm"]
f1_fake = bundle.get("f1_fake", acc)
f1_real = bundle.get("f1_real", acc)
dataset_name = bundle.get("dataset", "ISOT")
test_total = bundle.get("test_total", sum(sum(r) for r in cm))

with st.grid(5, gap="small"):
    st.metric("Total checked", stats["total"], border=True, height="stretch")
    st.metric("Real news", counts.get("REAL", 0), border=True, height="stretch")
    st.metric("Fake news", counts.get("FAKE", 0), border=True, height="stretch")
    st.metric("Avg confidence", f"{stats['avg_conf']}%", border=True, height="stretch")
    st.metric("Test accuracy", f"{acc}%", border=True, height="stretch")

left_col, right_col = st.columns(2)
with left_col:
    with st.container(border=True):
        st.subheader("Predictions per day", anchor=False)
        days = stats["days"]
        if days:
            raw_df = pd.DataFrame(days)
            pivot = (
                raw_df.pivot(index="d", columns="label", values="n")
                .fillna(0)
                .astype(int)
                .reset_index()
                .rename(columns={"d": "date"})
            )
            for col in ("REAL", "FAKE", "UNCERTAIN"):
                if col not in pivot.columns:
                    pivot[col] = 0
            pivot = pivot[["date", "REAL", "FAKE", "UNCERTAIN"]].sort_values("date")
            st.echarts_chart(
                {
                    "legend": {},
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": pivot},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "minInterval": 1},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Real",
                            "encode": {"x": "date", "y": "REAL"},
                            "itemStyle": {"color": "#059669"},
                        },
                        {
                            "type": "bar",
                            "name": "Fake",
                            "encode": {"x": "date", "y": "FAKE"},
                            "itemStyle": {"color": "#DC2626"},
                        },
                        {
                            "type": "bar",
                            "name": "Uncertain",
                            "encode": {"x": "date", "y": "UNCERTAIN"},
                            "itemStyle": {"color": "#D97706"},
                        },
                    ],
                },
                height=300,
                alt="Daily counts of real, fake, and uncertain predictions",
            )
        else:
            st.info(
                "Analyze an article on the Analyze page to populate daily prediction trends.",
                icon=":material/info:",
            )

with right_col:
    with st.container(border=True):
        st.subheader("Verdict distribution", anchor=False)
        dist_df = pd.DataFrame(
            [
                {"verdict": "Real", "count": counts.get("REAL", 0)},
                {"verdict": "Fake", "count": counts.get("FAKE", 0)},
                {"verdict": "Uncertain", "count": counts.get("UNCERTAIN", 0)},
            ]
        )
        if dist_df["count"].sum() > 0:
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                    "legend": {"bottom": 0},
                    "dataset": {"source": dist_df},
                    "color": ["#059669", "#DC2626", "#D97706"],
                    "series": [
                        {
                            "type": "pie",
                            "radius": ["45%", "72%"],
                            "encode": {"itemName": "verdict", "value": "count"},
                            "label": {"formatter": "{b}: {d}%"},
                        }
                    ],
                },
                height=300,
                alt="Share of real, fake, and uncertain predictions checked so far",
            )
        else:
            st.info(
                "No analyzed articles yet. Distribution will appear after your first check.",
                icon=":material/info:",
            )

with st.container(border=True):
    st.subheader(f"Confusion matrix ({dataset_name} test split · {test_total} articles)", anchor=False)
    st.caption(f"FAKE F1 score: {f1_fake}% · REAL F1 score: {f1_real}%")
    cm_df = pd.DataFrame(
        {
            "Actual \\ Predicted": ["**Actual FAKE**", "**Actual REAL**"],
            "Predicted FAKE": [f":green[{cm[0][0]}]", f":red[{cm[1][0]}]"],
            "Predicted REAL": [f":red[{cm[0][1]}]", f":green[{cm[1][1]}]"],
        }
    ).set_index("Actual \\ Predicted")
    st.table(
        cm_df,
        border="horizontal",
        width="content",
        alt="Confusion matrix showing true and false predictions on the ISOT test set",
    )
