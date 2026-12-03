"""Dashboard page — live prediction analytics and trained model evaluation charts."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import compute_confusion_metrics, fetch_dashboard_stats, get_top_model_terms
from st_helpers import get_model_bundle

st.title("Model and prediction dashboard", anchor=False)
st.caption(
    "Live history analytics paired with global feature weights and test-set evaluation metrics."
)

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

# Row 1: Daily activity + Verdict distribution
row1_left, row1_right = st.columns(2)
with row1_left:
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
                height=290,
                alt="Daily counts of real, fake, and uncertain predictions",
            )
        else:
            st.info(
                "Analyze an article on the Analyze page to populate daily prediction trends.",
                icon=":material/info:",
            )

with row1_right:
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
                height=290,
                alt="Share of real, fake, and uncertain predictions checked so far",
            )
        else:
            st.info(
                "No analyzed articles yet. Distribution will appear after your first check.",
                icon=":material/info:",
            )

# Row 2: Confidence histogram + Confidence trend
row2_left, row2_right = st.columns(2)
with row2_left:
    with st.container(border=True):
        st.subheader("Confidence score distribution", anchor=False)
        if stats["total"] > 0:
            bins_df = pd.DataFrame(stats["conf_bins"])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": bins_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "minInterval": 1},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Articles",
                            "encode": {"x": "bucket", "y": "count"},
                            "itemStyle": {"color": "#1D4ED8"},
                        }
                    ],
                },
                height=270,
                alt="Distribution of prediction confidence scores across percentage buckets",
            )
        else:
            st.info(
                "Confidence score distribution will appear once articles are checked.",
                icon=":material/info:",
            )

with row2_right:
    with st.container(border=True):
        st.subheader("Recent confidence trend", anchor=False)
        if stats["recent_trend"]:
            trend_df = pd.DataFrame(stats["recent_trend"])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": trend_df},
                    "xAxis": {"type": "category"},
                    "yAxis": {"type": "value", "min": 40, "max": 100},
                    "series": [
                        {
                            "type": "line",
                            "name": "Confidence %",
                            "smooth": True,
                            "areaStyle": {"opacity": 0.16},
                            "encode": {
                                "x": "check",
                                "y": "conf",
                                "tooltip": ["label", "conf"],
                            },
                            "itemStyle": {"color": "#7C3AED"},
                        }
                    ],
                },
                height=270,
                alt="Confidence percentage across the most recent analyzed articles",
            )
        else:
            st.info(
                "Confidence trend across recent checks will appear after analyzing articles.",
                icon=":material/info:",
            )

# Row 3: Global model feature weights + Test-set confusion matrix & F1 breakdown
row3_left, row3_right = st.columns(2)
with row3_left:
    with st.container(border=True):
        st.subheader("Top global model keywords (FAKE vs REAL)", anchor=False)
        st.caption(
            "Strongest positive (REAL) and negative (FAKE) Logistic Regression weights in model.pkl."
        )
        terms_df = pd.DataFrame(get_top_model_terms(bundle, n=8))
        fake_terms = terms_df[terms_df["class"] == "FAKE"].copy()
        real_terms = terms_df[terms_df["class"] == "REAL"].copy()
        combined_df = pd.concat([fake_terms, real_terms], ignore_index=True)
        combined_df["fake_w"] = combined_df.apply(
            lambda r: r["weight"] if r["weight"] < 0 else None, axis=1
        )
        combined_df["real_w"] = combined_df.apply(
            lambda r: r["weight"] if r["weight"] > 0 else None, axis=1
        )
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 105, "right": 24, "top": 32, "bottom": 24},
                "dataset": {"source": combined_df[["term", "fake_w", "real_w"]]},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Pushes FAKE",
                        "stack": "weights",
                        "encode": {"x": "fake_w", "y": "term"},
                        "itemStyle": {"color": "#DC2626"},
                    },
                    {
                        "type": "bar",
                        "name": "Pushes REAL",
                        "stack": "weights",
                        "encode": {"x": "real_w", "y": "term"},
                        "itemStyle": {"color": "#059669"},
                    },
                ],
            },
            height=410,
            alt="Top 16 global terms with the strongest fake-news and real-news classifier weights",
        )

with row3_right:
    with st.container(border=True):
        st.subheader(
            f"Test-set confusion matrix ({dataset_name} · {test_total} articles)",
            anchor=False,
        )
        st.caption(f"FAKE F1: {f1_fake}% · REAL F1: {f1_real}%")
        heat_data = [
            [0, 1, int(cm[0][0])],
            [1, 1, int(cm[0][1])],
            [0, 0, int(cm[1][0])],
            [1, 0, int(cm[1][1])],
        ]
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"left": 95, "right": 24, "top": 20, "bottom": 45},
                "xAxis": {
                    "type": "category",
                    "data": ["Pred FAKE", "Pred REAL"],
                    "splitArea": {"show": True},
                },
                "yAxis": {
                    "type": "category",
                    "data": ["Actual REAL", "Actual FAKE"],
                    "splitArea": {"show": True},
                },
                "visualMap": {
                    "min": 0,
                    "max": int(max(cm[0][0], cm[0][1], cm[1][0], cm[1][1])),
                    "show": False,
                    "inRange": {"color": ["#FEE2E2", "#BBF7D0", "#16A34A"]},
                },
                "series": [
                    {
                        "type": "heatmap",
                        "data": heat_data,
                        "label": {"show": True, "fontSize": 15, "fontWeight": "bold"},
                    }
                ],
            },
            height=210,
            alt="Confusion matrix heatmap showing correct and misclassified ISOT test articles",
        )

        metrics_df = pd.DataFrame(compute_confusion_metrics(cm))
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis"},
                "grid": {"left": 55, "right": 16, "top": 30, "bottom": 24},
                "dataset": {"source": metrics_df},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "min": 90, "max": 100},
                "series": [
                    {
                        "type": "bar",
                        "name": "Precision %",
                        "encode": {"x": "class", "y": "precision"},
                        "itemStyle": {"color": "#1D4ED8"},
                    },
                    {
                        "type": "bar",
                        "name": "Recall %",
                        "encode": {"x": "class", "y": "recall"},
                        "itemStyle": {"color": "#059669"},
                    },
                    {
                        "type": "bar",
                        "name": "F1 %",
                        "encode": {"x": "class", "y": "f1"},
                        "itemStyle": {"color": "#7C3AED"},
                    },
                ],
            },
            height=190,
            alt="Precision, recall, and F1 scores for FAKE and REAL classes on the test set",
        )
