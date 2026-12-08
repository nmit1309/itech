"""Thành phần giao diện dùng lại (4B-UI, chỉ hình thức).

Mỗi thành phần có một hàm *_html thuần (để test) và một hàm vẽ bằng st.html. Thành phần **không định dạng số**:
mọi giá trị nhận vào đã là chuỗi in sẵn (get_number của sổ số liệu, hoặc view.fmt trên artifact có khai báo).
Mọi chuỗi đưa vào HTML đều được escape (kể cả câu LLM từ cache); chỉ cú pháp **đậm** của các mẫu chữ trong text.py
được đổi thành <strong> sau khi escape.
"""

from __future__ import annotations

import html
import re
from typing import Iterable, List, Optional, Sequence

import streamlit as st

_BOLD = re.compile(r"\*\*(.+?)\*\*")


def esc(s) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def rich(s) -> str:
    """Escape, then **x** -> <strong>x</strong> (markdown bold of the text.py templates only)."""
    return _BOLD.sub(r"<strong>\1</strong>", esc(s))


def _show(markup: str) -> None:
    st.html(markup)


_STYLE = re.compile(r"<style\b.*?</style>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")


def visible_text(markup: str) -> str:
    """Text a reader sees in an st.html block: no <style> content, no tags, entities decoded (for the scans)."""
    return html.unescape(_TAG.sub(" ", _STYLE.sub(" ", markup)))


# ---------------------------------------------------------------- brand, labels
def brand_html(sub: str, logo_src: Optional[str] = None) -> str:
    mark = (f'<img src="{esc(logo_src)}" alt="SmartCoach">' if logo_src
            else '<span class="sc-wordmark">SMART<b>COACH</b></span>')
    return f'<div class="sc-brand">{mark}<span class="sc-sub">{esc(sub)}</span></div>'


def label_html(text: str, accent: bool = False) -> str:
    return f'<div class="sc-label{" accent" if accent else ""}">{esc(text)}</div>'


def label(text: str, accent: bool = False) -> None:
    _show(label_html(text, accent))


# ---------------------------------------------------------------- hero
def hero_html(label_text: str, title: str, value: Optional[str] = None, unit: str = "",
              chips: Sequence[str] = (), body: Optional[str] = None) -> str:
    long = " long" if len(title) > 28 else ""
    parts = [f'<div class="sc-hero">', label_html(label_text, accent=True),
             f'<div class="sc-title{long}">{esc(title)}</div>', '<div class="sc-underline"></div>']
    if value is not None:
        chip = "".join(f'<span class="sc-chip">{esc(c)}</span>' for c in chips)
        parts.append(f'<div><span class="sc-value">{esc(value)}</span><span class="sc-unit">{esc(unit)}</span>{chip}</div>')
    if body:
        parts.append(f'<div class="sc-body">{rich(body)}</div>')
    parts.append("</div>")
    return "".join(parts)


def hero(label_text: str, title: str, value: Optional[str] = None, unit: str = "", chips: Sequence[str] = (),
         body: Optional[str] = None) -> None:
    _show(hero_html(label_text, title, value, unit, chips, body))


# ---------------------------------------------------------------- bar list
def bar_list_html(rows: Iterable[dict]) -> str:
    """rows: {rank (str), name, value (printed str), frac (0..1, bar length only), highlight (bool)}."""
    items = []
    for r in rows:
        frac = min(max(float(r.get("frac", 0.0)), 0.0), 1.0)
        hl = " hl" if r.get("highlight") else ""
        items.append(f'<li class="sc-row{hl}"><span class="sc-rank">{esc(r["rank"])}</span>'
                     f'<span class="sc-name">{esc(r["name"])}</span><span class="sc-val">{esc(r["value"])}</span>'
                     f'<span class="sc-track"><span class="sc-fill" style="display:block;width:{frac * 100:.1f}%">'
                     f'</span></span></li>')
    return f'<ul class="sc-bars">{"".join(items)}</ul>'


def bar_list(rows: Iterable[dict]) -> None:
    _show(bar_list_html(rows))


# ---------------------------------------------------------------- segmented control
def segmented(label_text: str, options: Sequence, selected, key: str, format_func=str):
    """Segmented buttons (like Q1-Q4 of the mockup). Never returns None: a cleared selection falls back to `selected`."""
    v = st.segmented_control(label_text, list(options), default=selected, key=key, format_func=format_func,
                             selection_mode="single")
    return selected if v is None else v


# ---------------------------------------------------------------- stat tile
def stat_tile_html(label_text: str, value: str, ci: Optional[str] = None, note: Optional[str] = None) -> str:
    ci_html = f'<span class="sc-ci">{esc(ci)}</span>' if ci else ""
    note_html = f'<div class="sc-note">{rich(note)}</div>' if note else ""
    return (f'<div class="sc-tile">{label_html(label_text)}<div><span class="sc-big">{esc(value)}</span>{ci_html}</div>'
            f'{note_html}</div>')


def stat_tile(label_text: str, value: str, ci: Optional[str] = None, note: Optional[str] = None) -> None:
    _show(stat_tile_html(label_text, value, ci, note))


# ---------------------------------------------------------------- notes, panel, footer
def note_list_html(items: Iterable[str]) -> str:
    lis = "".join(f"<li>{rich(x)}</li>" for x in items if x)
    return f'<ul class="sc-notes">{lis}</ul>' if lis else ""


def note_list(items: Iterable[str]) -> None:
    markup = note_list_html(items)
    if markup:
        _show(markup)


def panel_html(title: Optional[str], body: str) -> str:
    head = label_html(title) if title else ""
    return f'<div class="sc-panel">{head}<div class="sc-body">{rich(body)}</div></div>'


def panel(title: Optional[str], body: str) -> None:
    _show(panel_html(title, body))


def footer_disclaimer_html(text: str) -> str:
    return f'<div class="sc-footer">{rich(text)}</div>'


def footer_disclaimer(text: str) -> None:
    _show(footer_disclaimer_html(text))


# ---------------------------------------------------------------- diverging bars (context page)
def diverging_html(rows: List[dict], scale: float) -> str:
    """rows in the order given (registration order, never sorted by size): {cid, name, value (printed), ci (printed),
    diff, lo, hi (floats, bar geometry only), passed (bool), status (printed), dim (bool)}. Axis: -scale .. +scale."""
    def pos(x: float) -> float:
        return 50.0 + 50.0 * max(-1.0, min(1.0, x / scale))

    items = []
    for r in rows:
        a, b = sorted((pos(0.0), pos(r["diff"])))
        lo, hi = sorted((pos(r["lo"]), pos(r["hi"])))
        cls = " ".join(c for c in ("pass" if r["passed"] else "", "dim" if r.get("dim") else "") if c)
        items.append(
            f'<li class="{cls}" data-cmp="{esc(r["cid"])}" data-tactic="{esc(r["tactic"])}">'
            f'<span class="sc-name"><span class="sc-cid">{esc(r["cid"])}</span>{esc(r["name"])}</span>'
            f'<span class="sc-axis"><span class="sc-zero"></span>'
            f'<span class="sc-bar" style="left:{a:.2f}%;width:{b - a:.2f}%"></span>'
            f'<span class="sc-ci" style="left:{lo:.2f}%;width:{hi - lo:.2f}%"></span></span>'
            f'<span><span class="sc-num">{esc(r["value"])}</span><span class="sc-cis">{esc(r["ci"])}</span></span>'
            f'<span class="sc-status">{esc(r["status"])}</span></li>')
    return f'<ul class="sc-div">{"".join(items)}</ul>'


def diverging(rows: List[dict], scale: float) -> None:
    _show(diverging_html(rows, scale))
