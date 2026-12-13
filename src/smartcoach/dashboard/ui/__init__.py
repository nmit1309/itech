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
        _ensure_remote_bundle()
        b = load_bundle()
    except (BundleError, FileNotFoundError, KeyError, RuntimeError) as e:
        st.error(f"Không nạp được bundle dashboard: {e}")
        return None
    st.warning(text.banner(b.get_number))
    runtime_strip(b)
    st.title(title)
    local_status_sidebar()
    return b


@st.cache_resource(show_spinner="Đang tải bundle dashboard…")
def _ensure_remote_bundle() -> bool:
    """Streamlit Cloud: tải bundle riêng tư một lần mỗi tiến trình (dashboard/remote.py). Trên máy: không làm gì.
    Lỗi không được cache, nên lần tải lại trang sau sẽ thử lại."""
    from smartcoach.dashboard import remote
    return remote.ensure_bundle()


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

    from smartcoach.llm import live

    cfg = load_config()
    stale = llm_client.stale_entries(cfg)
    if stale:
        st.sidebar.warning(text.LLM_STALE_CACHE.format(n=len(stale)))
    if live.enabled():                               # D53: SMARTCOACH_LLM_LIVE=1 at start-up
        a = live.availability(cfg)
        if a.ok:
            st.sidebar.info(f"**{text.LIVE_MODE_ON}**. {text.LIVE_MODE_ON_NOTE}")
        else:
            st.sidebar.warning(text.LIVE_MODE_OFF.format(reason=a.reason))
    if cfg.provider != "ollama":
        return
    s = local.status(cfg)
    if s.ready:
        st.sidebar.caption(text.LOCAL_READY.format(model=s.model))
    else:
        st.sidebar.caption(text.LOCAL_CACHE_ONLY if cfg.cache_only else text.LOCAL_DOWN)


def _limit() -> str:
    from smartcoach.llm import live
    return f"{live.TIMEOUT_S:.0f}"


def live_help(cfg) -> str:
    """Typical seconds per request from the frozen cache build's ledger (read only), and the page's time limit."""
    from smartcoach.llm import local
    m = local.median_duration_s(cfg)
    if m is None:
        return text.LLM_LIVE_HELP.format(limit=_limit())
    return text.LLM_LIVE_HELP_TIME.format(seconds=f"{m:.0f}", limit=_limit())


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
    if out.get("live"):                              # D53: generated in this session, never rated, never counted
        if out["source"] == llm_client.SOURCE_LLM:
            return [text.LLM_AI_NOTE, text.LLM_SOURCE.format(source=text.SOURCE_LIVE), text.LLM_NOTE,
                    text.LLM_LIVE_NOTE]
        return [src, text.LLM_FALLBACK_NOTE, text.LLM_LIVE_NOTE]
    if out["source"] == llm_client.SOURCE_LLM:
        return [text.LLM_AI_NOTE, src, text.LLM_NOTE]
    tried = bool(out.get("attempts")) or bool(out.get("refused"))
    return [src, text.LLM_FALLBACK_NOTE if tried else text.LLM_TEMPLATE_NOTE]


def _live_box(cfg, f, out: dict, wkey: str) -> dict:
    """D53: nút [Sinh lại bằng AI] (chỉ khi SMARTCOACH_LLM_LIVE=1, Ollama chạy đúng model và digest, prompt đúng bản
    đóng băng). Đang sinh: thanh tiến trình với thời gian chờ ước tính, nút bị khóa. Quá live.TIMEOUT_S giây hoặc lỗi:
    hiện văn bản của cache (hoặc câu mẫu). Kết quả qua validator như thường, ghi vào outputs/llm_live/."""
    from smartcoach.llm import live, local

    a = live.availability(cfg)
    if not a.ok:                                     # no button; say why; cache mode
        st.caption(text.LLM_LIVE_UNAVAILABLE.format(reason=a.reason))
        return out
    busy, done, err = f"{wkey}_busy", f"{wkey}_live", f"{wkey}_err"
    st.button(text.LLM_LIVE_BUTTON, key=wkey, disabled=bool(st.session_state.get(busy)),
              on_click=lambda: st.session_state.update({busy: True, err: None}))
    st.caption(live_help(cfg))
    if st.session_state.get(busy):
        est = local.median_duration_s(cfg)
        denom = est if est else live.TIMEOUT_S
        bar = st.progress(0.0, text=text.LLM_LIVE_PROGRESS.format(elapsed="0", limit=_limit()))

        def tick(elapsed: float) -> None:
            msg = (text.LLM_LIVE_PROGRESS_EST.format(elapsed=f"{elapsed:.0f}", est=f"{est:.0f}", limit=_limit())
                   if est else text.LLM_LIVE_PROGRESS.format(elapsed=f"{elapsed:.0f}", limit=_limit()))
            bar.progress(min(elapsed / denom, 0.95), text=msg)
        try:
            res = live.generate(f, cfg, on_tick=tick)
        finally:
            st.session_state[busy] = False
        if res.status == "ok":
            st.session_state[done] = res.out
        else:                                        # timeout or error: back to the cached text
            st.session_state.pop(done, None)
            st.session_state[err] = (text.LLM_LIVE_TIMEOUT.format(limit=_limit()) if res.status == "timeout"
                                     else text.LLM_LIVE_ERROR.format(err=res.error))
        st.rerun()                                   # redraw with the button unlocked
    if st.session_state.get(err):
        st.caption(st.session_state[err])
    return st.session_state.get(done) or out


def llm_box(b: Bundle, kind: str, key: str) -> None:
    """Ô giải thích bằng lời: cache -> câu mẫu. client chỉ tạo khi bấm nút.
    Ollama: nút [Sinh lại bằng AI] chỉ ở ô pha bóng và chỉ ở chế độ AI trực tiếp (SMARTCOACH_LLM_LIVE=1, D53; ghi vào
    outputs/llm_live/). Ô bối cảnh C1, C2 luôn là câu mẫu (D48), kể cả ở chế độ đó.
    Provider khác: nút [Sinh] khi cache_only=false và chưa có cache.
    Dưới ô: ô mở rộng hiện đúng phần facts gửi cho AI (payload; không có nhãn người, không có tracking)."""
    from smartcoach.llm import client as llm_client
    from smartcoach.llm import live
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
            if live.enabled() and kind == "possession" and not out.get("fixed_template"):
                out = _live_box(cfg, f, out, f"llm_live_{kind}_{key}")
        elif not cfg.cache_only and out["shown_source"] != llm_client.SOURCE_CACHE and not out.get("fixed_template"):
            if st.button(text.LLM_BUTTON, key=f"llm_{kind}_{key}"):
                try:
                    out = llm_client.explain(
                        f, cfg, make_llm=lambda: llm_client.make_llm(cfg, _api_key(llm_client.api_key_env(cfg))))
                except Exception as e:   # API down, no key, rate or cost cap: keep the template
                    st.caption(text.LLM_ERROR.format(err=type(e).__name__))
        st.markdown(out["text"])
        if kind == "overview" and text.OVERVIEW_AI_PHRASE in out["text"]:   # D54: frozen AI sentence, note below it
            st.caption(text.OVERVIEW_AI_NOTE)
        for c in llm_captions(out):
            st.caption(c)
        if kind == "possession":                     # D46: (a) and (c) are written by code, not by the AI
            st.caption(text.LLM_COMPOSED_NOTE)
        if kind == "possession" and text.DEFENDER_TERM_OLD in out["text"].lower():   # D54: old term kept in frozen text
            st.caption(text.LLM_DEFENDER_NOTE_AI if out["source"] == llm_client.SOURCE_LLM else text.LLM_DEFENDER_NOTE)
    if not out.get("fixed_template"):                # nothing is sent to the AI for a template-only box (D48)
        with st.expander(text.LLM_FACTS_EXPANDER):
            if kind == "overview":                   # D54: the page wording changed after the cache was made
                st.caption(text.OVERVIEW_FACTS_NOTE)
            st.code(payload_json(f), language="json")    # exactly what was sent to the LLM
