"""Tra cứu bối cảnh (mô tả, Giai đoạn 4B; thay "gợi ý chiến thuật", D41). Chỉ gọi hàm."""

import pandas as pd
import streamlit as st

from smartcoach.dashboard import context as ctx
from smartcoach.dashboard import plots, text, ui
from smartcoach.dashboard.view import CLASS_VI, fmt

b = ui.page(text.CTX_TITLE)
if b is not None:
    st.caption(text.CTX_INTRO)
    c1, c2 = st.columns(2)
    dim = c1.selectbox("Chiều", list(ctx.DIMENSIONS), key="dim", format_func=lambda d: ctx.DIMENSION_VI[d])
    cell = c2.selectbox("Ô", ctx.DIMENSIONS[dim], key="cell", format_func=lambda c: ctx.CELL_VI[c])
    hit = ctx.comparison_for_cell(dim, cell)
    if hit is None:
        st.info(text.CTX_NO_COMPARISON)
    else:
        cid, side = hit
        sides = ctx.COMPARISON_CELLS[cid]
        names = {s: " hoặc ".join(ctx.CELL_VI[c] for c in sides[s][1]) for s in ("x", "ref")}
        st.markdown(text.CTX_SIDE.format(side="nhóm so sánh" if side == "x" else "nhóm tham chiếu", cid=cid,
                                         x=names["x"], ref=names["ref"]))
        rows = b.context[b.context["comparison"] == cid].copy()
        rows["tactic_vi"] = rows["tactic"].map(CLASS_VI)
        st.plotly_chart(plots.diff_bars(rows, f"{cid}: {names['x']} − {names['ref']}"), width="stretch",
                        key="diff")
        st.dataframe(pd.DataFrame({
            "lớp được model phân loại": rows["tactic_vi"],
            "hiệu (điểm %)": [fmt(v, 2, sign=True) for v in rows["diff_pp"]],
            "CI Holm": [f"[{fmt(lo, 2)}; {fmt(hi, 2)}]" for lo, hi in zip(rows["holm_ci_lo_pp"], rows["holm_ci_hi_pp"])],
            "kết luận": rows["status_text"],
        }), hide_index=True, width="stretch")
        ui.llm_box(b, "context_cell", cid)
