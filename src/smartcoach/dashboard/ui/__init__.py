"""Thành phần Streamlit dùng chung cho các trang 4B (dải cảnh báo, thẻ số, ô giải thích bằng lời).

4B-UI: hệ thiết kế ở ui/theme.py (token, CSS, template Plotly), thành phần HTML ở ui/components.py. Các phần tử mà
test và scripts/check_demo.py so khớp nguyên văn (banner st.warning, câu LLM st.markdown, ghi chú st.caption) giữ là
phần tử Streamlit gốc; chỉ đổi kiểu bằng CSS."""

from __future__ import annotations

from typing import Callable, Optional

import streamlit as st

from smartcoach.dashboard import text
from smartcoach.dashboard.bundle import BundleError
from smartcoach.dashboard.view import Bundle, load_bundle


LOGO = "app/assets/logo.png"


def inject_theme() -> None:
    """Stylesheet once per run (st.html with only <style>: takes no space)."""
    from smartcoach.dashboard.ui import theme
    st.html(f"<style>{theme.css()}</style>")


def brand() -> None:
    """Logo (app/assets/logo.png if present, else a text wordmark) and the sub-line."""
    import base64
    from smartcoach.dashboard.ui import components
    from smartcoach.dashboard.view import ROOT
    p = ROOT / LOGO
    src = f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" if p.exists() else None
    components._show(components.brand_html(text.BRAND_SUB, src))


def page(title: str) -> Optional[Bundle]:
    """Page setup + bundle (sha256-checked) + fixed warning strip. Returns None (and shows the error) on failure."""
    st.set_page_config(page_title=text.APP_TITLE, layout="wide")
    inject_theme()
    brand()
    try:
        b = load_bundle()
    except (BundleError, FileNotFoundError, KeyError) as e:
        st.error(f"Không nạp được bundle dashboard: {e}")
        return None
    st.warning(text.banner(b.get_number))
    runtime_strip(b)
    st.title(title)
    local_status_sidebar()
    return b


def runtime_strip(b: Bundle) -> None:
    """D50: a runtime file of the manifest (view.RUNTIME_INPUTS, model_page_artifacts) changed since the build:
    one warning strip naming the files; the page keeps running. Build-time inputs are checked by check_demo only."""
    from smartcoach.dashboard.view import runtime_changed
    changed = runtime_changed(b)
    if changed:
        st.warning(text.STALE_RUNTIME.format(files=", ".join(f"`{f}`" for f in changed)))


def local_status_sidebar() -> None:
    """Dòng trạng thái AI trên máy (chỉ khi provider: ollama). Không bao giờ báo lỗi đỏ.
    Cache có mục lệch prompt_sha256 hoặc model/digest so với config: cảnh báo vàng; các mục đó coi như chưa có cache."""
    from smartcoach.llm import client as llm_client
    from smartcoach.llm import local
    from smartcoach.llm.config import load_config

    cfg = load_config()
    stale = llm_client.stale_entries(cfg)
    if stale:
        st.sidebar.warning(text.LLM_STALE_CACHE.format(n=len(stale)))
    if cfg.provider != "ollama":
        return
    s = local.status(cfg)
    st.sidebar.caption(text.LOCAL_READY.format(model=s.model) if s.ready else text.LOCAL_DOWN)


LIVE_DIR = "outputs/llm/live"


def live_config(cfg):
    """Config cho sinh lại trực tiếp: ghi vào outputs/llm/live/, không bao giờ vào cache đã chốt."""
    import dataclasses
    from smartcoach.llm.config import ROOT
    return dataclasses.replace(cfg, cache_dir=ROOT / LIVE_DIR, cache_only=False)


def live_help(cfg) -> str:
    from smartcoach.llm import local
    m = local.median_duration_s(cfg)
    return text.LLM_LIVE_HELP if m is None else text.LLM_LIVE_HELP_TIME.format(seconds=f"{m:.0f}")


def footer(b: Bundle) -> None:
    """Footer repeating the banner, word for word."""
    from smartcoach.dashboard.ui import components
    components.footer_disclaimer(text.banner(b.get_number))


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
    if out.get("fixed_template"):                    # D48: context cells never use the AI
        return [src, text.LLM_FIXED_TEMPLATE_NOTE]
    if out["source"] == llm_client.SOURCE_LLM and out.get("live"):
        return [text.LLM_AI_NOTE, text.LLM_SOURCE.format(source=text.SOURCE_LIVE), text.LLM_NOTE]
    if out["source"] == llm_client.SOURCE_LLM:
        return [text.LLM_AI_NOTE, src, text.LLM_NOTE]
    tried = bool(out.get("attempts")) or bool(out.get("refused"))
    return [src, text.LLM_FALLBACK_NOTE if tried else text.LLM_TEMPLATE_NOTE]


def _live_box(cfg, f, out: dict, wkey: str) -> dict:
    """Nút [Sinh lại trực tiếp] (Ollama, cache_only=false, server đang chạy). Đang sinh: spinner, nút bị khóa.
    Kết quả qua validator như thường, ghi vào outputs/llm/live/, không đụng cache đã chốt."""
    from smartcoach.llm import client as llm_client
    from smartcoach.llm import local

    if not local.status(cfg).ready:
        return out                                   # Ollama not running: no button, no red error
    busy, done, err = f"{wkey}_busy", f"{wkey}_live", f"{wkey}_err"
    st.button(text.LLM_LIVE_BUTTON, key=wkey, disabled=bool(st.session_state.get(busy)),
              on_click=lambda: st.session_state.update({busy: True, err: None}))
    st.caption(live_help(cfg))
    if st.session_state.get(busy):
        lc = live_config(cfg)
        try:
            with st.spinner(text.LLM_LIVE_SPINNER):
                res = llm_client.explain(f, lc, make_llm=lambda: llm_client.make_llm(lc, None), tag="live",
                                         read_cache=False)
            st.session_state[done] = {**res, "live": True}
        except Exception as e:   # timeout, server gone: keep what was shown
            st.session_state[err] = type(e).__name__
        finally:
            st.session_state[busy] = False
        st.rerun()                                   # redraw with the button unlocked
    if st.session_state.get(err):
        st.caption(text.LLM_LIVE_ERROR.format(err=st.session_state[err]))
    return st.session_state.get(done) or out


def llm_box(b: Bundle, kind: str, key: str) -> None:
    """Ô giải thích bằng lời: cache -> câu mẫu. client chỉ tạo khi bấm nút.
    Ollama: nút [Sinh lại trực tiếp] khi cache_only=false và Ollama đang chạy (ghi vào outputs/llm/live/).
    Provider khác: nút [Sinh] khi cache_only=false và chưa có cache.
    Dưới ô: ô mở rộng hiện đúng phần facts gửi cho AI (payload; không có nhãn người, không có tracking)."""
    from smartcoach.llm import client as llm_client
    from smartcoach.llm.config import load_config
    from smartcoach.llm.facts import build_facts, payload_json

    cfg = load_config()
    f = build_facts(b, kind, key)
    out = llm_client.explain(f, cfg)
    from smartcoach.dashboard.ui import components
    with st.container(border=True, key="sc_llm_box"):
        # D48: a context cell never uses the AI, so its box keeps the neutral title
        components.label(text.LLM_TITLE if out.get("fixed_template") else text.LLM_TITLE_AI, accent=True)
        if cfg.provider == "ollama":
            if not cfg.cache_only and not out.get("fixed_template"):
                out = _live_box(cfg, f, out, f"llm_live_{kind}_{key}")
        elif not cfg.cache_only and out["shown_source"] != llm_client.SOURCE_CACHE and not out.get("fixed_template"):
            if st.button(text.LLM_BUTTON, key=f"llm_{kind}_{key}"):
                try:
                    out = llm_client.explain(
                        f, cfg, make_llm=lambda: llm_client.make_llm(cfg, _api_key(llm_client.api_key_env(cfg))))
                except Exception as e:   # API down, no key, rate or cost cap: keep the template
                    st.caption(text.LLM_ERROR.format(err=type(e).__name__))
        st.markdown(out["text"])
        for c in llm_captions(out):
            st.caption(c)
        if kind == "possession":                     # D46: (a) and (c) are written by code, not by the AI
            st.caption(text.LLM_COMPOSED_NOTE)
    if not out.get("fixed_template"):                # nothing is sent to the AI for a template-only box (D48)
        with st.expander(text.LLM_FACTS_EXPANDER):
            st.code(payload_json(f), language="json")    # exactly what was sent to the LLM
