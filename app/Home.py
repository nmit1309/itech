"""Tổng quan (Giai đoạn 4B). Chạy: streamlit run app/Home.py. Chỉ gọi hàm; logic ở src/smartcoach/dashboard/."""

import streamlit as st

from smartcoach.dashboard import text, ui
from smartcoach.dashboard.view import lstm_rank_example
from smartcoach.dashboard.ui import components as uc

b = ui.page("Tổng quan")
if b is not None:
    g = b.get_number
    extra = {"lstm_rank_example": lstm_rank_example(b)}   # D54: ranks read from 1c_points.csv
    (t1, m1), *rest = text.HOME_MESSAGES
    left, right = st.columns([11, 9], gap="large")
    with left:
        uc.hero(text.HOME_HERO_LABEL, t1, body=text.fill(m1, g, extra))
    with right:
        uc.label(text.HOME_MORE)
        for title, body in rest:
            uc.panel(title, text.fill(body, g, extra))

    uc.label(text.HOME_STATS)
    tiles = [(text.CARD_R3, text.TILE_R3), (text.CARD_R4, text.TILE_R4), (text.CARD_R5, text.TILE_R5),
             (text.CARD_R6, text.TILE_R6), (text.CARD_CONTEXT, text.TILE_CONTEXT)]
    for row in (tiles[:3], tiles[3:]):
        cols = st.columns(3)
        for col, ((title, body), (value, ci)) in zip(cols, row):
            with col:
                uc.stat_tile(title, text.fill(value, g), text.fill(ci, g) if ci else None, text.fill(body, g))

    uc.label(text.LIMITATIONS_TITLE, accent=True)         # always open (no expander)
    uc.note_list(text.LIMITATIONS + text.LIMITATIONS_HOME_ONLY)   # D51: item 7 not sent to the AI

    ui.llm_box(b, "overview", "overview")
    ui.footer(b)
