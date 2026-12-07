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


def _api_key(env: Optional[str]) -> Optional[str]:
    import os
    if env is None or os.environ.get(env):   # None: Ollama, no key
        return None   # the SDK reads it
    try:
        return st.secrets.get(env)
    except Exception:   # no secrets file
        return None


def llm_captions(out: dict) -> list:
    """Ghi chú dưới ô LLM. Dựa vào `source` (văn bản đến từ đâu), không vào `shown_source` (cache hay không):
    một mục cache có thể chứa câu mẫu khi AI trượt hai lần hoặc từ chối.
    - văn bản AI: ghi chú AI + nguồn + ghi chú kiểm tra;
    - câu mẫu sau khi AI đã được gọi (trượt validator hoặc từ chối): ghi chú câu mẫu tự động;
    - câu mẫu vì chưa có cache (chưa gọi AI): ghi chú chưa có văn bản LLM."""
    from smartcoach.llm import client as llm_client

    src = text.LLM_SOURCE.format(source=out["shown_source"])
    if out["source"] == llm_client.SOURCE_LLM:
        return [text.LLM_AI_NOTE, src, text.LLM_NOTE]
    tried = bool(out.get("attempts")) or bool(out.get("refused"))
    return [src, text.LLM_FALLBACK_NOTE if tried else text.LLM_TEMPLATE_NOTE]


def llm_box(b: Bundle, kind: str, key: str) -> None:
    """Ô giải thích bằng lời: cache -> câu mẫu. Nút [Sinh] chỉ hiện khi cache_only=false; client chỉ tạo khi bấm.
    Dưới ô: ô mở rộng hiện đúng facts gửi cho AI (không có nhãn người, không có tracking)."""
    from smartcoach.llm import client as llm_client
    from smartcoach.llm.config import load_config
    from smartcoach.llm.facts import build_facts, facts_json

    cfg = load_config()
    f = build_facts(b, kind, key)
    out = llm_client.explain(f, cfg)
    with st.container(border=True):
        st.markdown(f"**{text.LLM_TITLE}**")
        if not cfg.cache_only and out["shown_source"] != llm_client.SOURCE_CACHE:
            if st.button(text.LLM_BUTTON, key=f"llm_{kind}_{key}"):
                try:
                    out = llm_client.explain(
                        f, cfg, make_llm=lambda: llm_client.make_llm(cfg, _api_key(llm_client.api_key_env(cfg))))
                except Exception as e:   # API down, no key, rate or cost cap: keep the template
                    st.caption(text.LLM_ERROR.format(err=type(e).__name__))
        st.markdown(out["text"])
        for c in llm_captions(out):
            st.caption(c)
    with st.expander(text.LLM_FACTS_EXPANDER):
        st.code(facts_json(f), language="json")
