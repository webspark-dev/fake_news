"""Streamlit-cached resource wrappers and Markdown highlighting helpers."""
from __future__ import annotations

import streamlit as st

from core import load_bundle


@st.cache_resource(show_spinner="Loading NLP model...")
def get_model_bundle():
    return load_bundle()


def _escape_md(segment: str) -> str:
    for ch in ("\\", "`", "*", "_", "{", "}", "[", "]", "<", ">", "$", "#"):
        segment = segment.replace(ch, "\\" + ch)
    return segment


def highlights_to_markdown(highlights: list[tuple[str, str]]) -> str:
    """Render (segment, class) tuples using native Streamlit colored backgrounds."""
    out: list[str] = []
    for seg, cls in highlights:
        escaped = _escape_md(seg)
        if cls == "fake":
            out.append(f":red-background[{escaped}]")
        elif cls == "real":
            out.append(f":green-background[{escaped}]")
        else:
            out.append(escaped)
    return "".join(out).replace("\n", "  \n")
