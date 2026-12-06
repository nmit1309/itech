"""Thành phần Streamlit dùng chung cho các trang 4B (dải cảnh báo, thẻ số, ô giải thích bằng lời)."""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

from smartcoach.dashboard import text
from smartcoach.dashboard.bundle import BundleError
from smartcoach.dashboard.view import Bundle, load_bundle


def page(title: str) -> Optional[Bundle]:
    """Page setup + bundle (sha256-checked) + fixed warning strip. Returns None (and shows the error) on failure."""
    st.set_page_config(page_title=text.APP_TITLE, layout="wide")
    try:
        b = load_bundle()
    except (BundleError, FileNotFoundError, KeyError) as e:
        st.error(f"Không nạp được bundle dashboard: {e}")
        return None
    st.warning(text.banner(b.get_number))
    st.title(title)
    return b


def card(title: str, template: str, get_number: Callable[[str], str]) -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(text.fill(template, get_number))


def llm_box(kind: str, key: str) -> None:
    """Placeholder of the LLM cell; the LLM layer (4B-4) fills it from the cache."""
    with st.container(border=True):
        st.markdown(f"**{text.LLM_TITLE}**")
        st.caption(text.LLM_NOT_READY)
