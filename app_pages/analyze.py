"""Analyze page — paste a news article or headline for real/fake classification."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from core import predict_text, save_prediction
from st_helpers import get_model_bundle, highlights_to_markdown

REAL_SAMPLE = (
    "The Federal Reserve held benchmark interest rates steady on Wednesday as officials "
    "cited moderating inflation and steady labor market growth in their quarterly policy statement."
)
FAKE_SAMPLE = (
    "SHOCKING secret exposed! Doctors don't want you to know about this miracle overnight "
    "cure banned by big pharma, viral leaked memo reveals!"
)

st.session_state.setdefault("news_input", "")
st.session_state.setdefault("last_analysis", None)


def _set_sample(sample_text: str) -> None:
    st.session_state.news_input = sample_text
    st.session_state.last_analysis = None


def _clear_input() -> None:
    st.session_state.news_input = ""
    st.session_state.last_analysis = None


st.title("Fake news detector", anchor=False)
st.caption(
    "TruthLens AI evaluates linguistic patterns using sublinear TF-IDF and logistic regression "
    "trained on the ISOT Fake and Real News dataset."
)

bundle = get_model_bundle()

with st.container(border=True):
    news_text = st.text_area(
        "News headline or article text",
        key="news_input",
        height=190,
        max_chars=5000,
        placeholder="Paste a news headline or article body here (minimum 10 characters)...",
    )
    char_count = len(news_text)
    st.caption(f"{char_count} / 5000 characters")

    with st.container(horizontal=True, vertical_alignment="center"):
        analyze_clicked = st.button(
            "Analyze news",
            type="primary",
            icon=":material/psychology:",
            key="analyze_btn",
        )
        st.button(
            "Real sample",
            icon=":material/verified:",
            on_click=_set_sample,
            args=(REAL_SAMPLE,),
            key="real_sample_btn",
        )
        st.button(
            "Fake sample",
            icon=":material/gpp_bad:",
            on_click=_set_sample,
            args=(FAKE_SAMPLE,),
            key="fake_sample_btn",
        )
        st.button(
            "Clear",
            icon=":material/clear:",
            on_click=_clear_input,
            key="clear_btn",
        )

if analyze_clicked:
    stripped = news_text.strip()
    if len(stripped) < 10:
        st.warning(
            "Please enter at least 10 characters before running analysis.",
            title="Input too short",
            icon=":material/warning:",
        )
        st.session_state.last_analysis = None
    else:
        res = predict_text(bundle, stripped)
        save_prediction(stripped, res["label"], res["conf"])
        st.session_state.last_analysis = {"text": stripped, "res": res}

analysis = st.session_state.get("last_analysis")
if analysis:
    res = analysis["res"]
    label = res["label"]

    with st.container(border=True):
        if label == "REAL":
            st.success(
                f"Model confidence: {res['conf']}% (Real {res['pr']}% vs Fake {res['pf']}%)",
                title="Verdict: REAL NEWS",
                icon=":material/verified:",
            )
        elif label == "FAKE":
            st.error(
                f"Model confidence: {res['conf']}% (Fake {res['pf']}% vs Real {res['pr']}%)",
                title="Verdict: FAKE NEWS",
                icon=":material/gpp_bad:",
            )
        else:
            st.warning(
                f"Model confidence: {res['conf']}% (Fake {res['pf']}% vs Real {res['pr']}%)",
                title="Verdict: UNCERTAIN",
                icon=":material/help:",
            )

        c1, c2, c3 = st.columns(3)
        c1.metric("Model confidence", f"{res['conf']}%", border=True, height="stretch")
        c2.metric("Fake probability", f"{res['pf']}%", border=True, height="stretch")
        c3.metric("Real probability", f"{res['pr']}%", border=True, height="stretch")

        st.progress(
            min(100, max(0, int(round(res["conf"])))),
            text=f"Confidence score: {res['conf']}%",
        )
        st.info(res["reason"], title="Why this score", icon=":material/info:")

    left_col, right_col = st.columns(2)
    with left_col:
        with st.container(border=True):
            st.subheader("Words pushing toward FAKE", anchor=False)
            if res["fake_words"]:
                fake_df = pd.DataFrame(
                    reversed(res["fake_words"]), columns=["term", "weight"]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 90, "right": 24, "top": 12, "bottom": 24},
                        "dataset": {"source": fake_df},
                        "xAxis": {"type": "value", "max": 100},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Fake signal",
                                "encode": {"x": "weight", "y": "term"},
                                "itemStyle": {"color": "#DC2626"},
                            }
                        ],
                    },
                    height=max(180, 44 * len(fake_df) + 40),
                    alt="Top terms pushing the prediction toward fake news",
                )
            else:
                st.caption("No notable fake-leaning terms matched.")

    with right_col:
        with st.container(border=True):
            st.subheader("Words pushing toward REAL", anchor=False)
            if res["real_words"]:
                real_df = pd.DataFrame(
                    reversed(res["real_words"]), columns=["term", "weight"]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "grid": {"left": 90, "right": 24, "top": 12, "bottom": 24},
                        "dataset": {"source": real_df},
                        "xAxis": {"type": "value", "max": 100},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Real signal",
                                "encode": {"x": "weight", "y": "term"},
                                "itemStyle": {"color": "#059669"},
                            }
                        ],
                    },
                    height=max(180, 44 * len(real_df) + 40),
                    alt="Top terms pushing the prediction toward real news",
                )
            else:
                st.caption("No notable real-leaning terms matched.")

    with st.container(border=True):
        st.subheader("Text style signals", anchor=False)
        stats = res["stats"]
        with st.grid(6, gap="small"):
            st.metric("Words", stats["words"], border=True, height="stretch")
            st.metric("Clickbait / hedge", stats["clickbait"], border=True, height="stretch")
            st.metric("Exclamations", stats["exclaims"], border=True, height="stretch")
            st.metric("Questions", stats["questions"], border=True, height="stretch")
            st.metric("ALL-CAPS", stats["caps"], border=True, height="stretch")
            st.metric("Quotes", stats["quotes"], border=True, height="stretch")

        st.markdown("**Analyzed text** (:red-background[Fake-leaning] · :green-background[Real-leaning])")
        with st.container(border=True):
            st.markdown(highlights_to_markdown(res["highlights"]))
