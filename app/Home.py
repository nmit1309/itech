"""Tổng quan (Giai đoạn 4B). Chạy: streamlit run app/Home.py. Chỉ gọi hàm; logic ở src/smartcoach/dashboard/."""

import streamlit as st

from smartcoach.dashboard import text, ui

b = ui.page("Tổng quan")
if b is not None:
    g = b.get_number
    cols = st.columns(len(text.HOME_MESSAGES))
    for col, (title, body) in zip(cols, text.HOME_MESSAGES):
        with col:
            ui.card(title, body, g)

    r = st.columns(2)
    with r[0]:
        ui.card(*text.CARD_R3, g)
        ui.card(*text.CARD_R5, g)
    with r[1]:
        ui.card(*text.CARD_R4, g)
        ui.card(*text.CARD_R6, g)
    ui.card(*text.CARD_CONTEXT, g)

    with st.expander(text.LIMITATIONS_TITLE, expanded=True):
        st.markdown("\n".join(f"- {x}" for x in text.LIMITATIONS))

    ui.llm_box(b, "overview", "overview")
