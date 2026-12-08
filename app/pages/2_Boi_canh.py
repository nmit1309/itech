"""Tra cứu bối cảnh (mô tả, Giai đoạn 4B; thay "gợi ý chiến thuật", D41). Chỉ gọi hàm."""

import pandas as pd
import streamlit as st

from smartcoach.dashboard import context as ctx
from smartcoach.dashboard import text, ui
from smartcoach.dashboard.ui import components as uc
from smartcoach.dashboard.view import CLASS_VI, fmt

b = ui.page(text.CTX_TITLE)
if b is not None:
    st.caption(text.CTX_INTRO)
    allrows = ctx.registered_order(b.context)
    left, right = st.columns([9, 11], gap="large")
    with left:
        uc.label(text.CTX_SELECTED)
        dims = list(ctx.DIMENSIONS)
        dim = uc.segmented(text.CTX_DIM_LABEL, dims, dims[0], key="dim", format_func=lambda d: ctx.DIMENSION_VI[d])
        cells = ctx.DIMENSIONS[dim]
        cell = uc.segmented(text.CTX_CELL_LABEL, cells, cells[0], key="cell", format_func=lambda c: ctx.CELL_VI[c])
        hit = ctx.comparison_for_cell(dim, cell)
        if hit is None:
            st.info(text.CTX_NO_COMPARISON)
        else:
            cid, side = hit
            sides = ctx.COMPARISON_CELLS[cid]
            names = {s: " hoặc ".join(ctx.CELL_VI[c] for c in sides[s][1]) for s in ("x", "ref")}
            st.markdown(text.CTX_SIDE.format(side="nhóm so sánh" if side == "x" else "nhóm tham chiếu", cid=cid,
                                             x=names["x"], ref=names["ref"]))
    with right:
        uc.label(text.CTX_ALL)
        sel = hit[0] if hit else None
        scale = 1.1 * float(pd.concat([allrows["holm_ci_lo_pp"].abs(), allrows["holm_ci_hi_pp"].abs()]).max())
        uc.diverging([{
            "cid": r["comparison"], "tactic": r["tactic"], "name": CLASS_VI[r["tactic"]],
            "value": fmt(r["diff_pp"], 2, sign=True), "ci": f"[{fmt(r['holm_ci_lo_pp'], 2)}; {fmt(r['holm_ci_hi_pp'], 2)}]",
            "diff": r["diff_pp"], "lo": r["holm_ci_lo_pp"], "hi": r["holm_ci_hi_pp"],
            "passed": r["status"] == ctx.STATUS_PASSED, "status": r["status_text"],
            "dim": sel is not None and r["comparison"] != sel,
        } for _, r in allrows.iterrows()], scale)
    if hit is not None:
        rows = allrows[allrows["comparison"] == hit[0]]
        st.dataframe(pd.DataFrame({
            "lớp được model phân loại": rows["tactic"].map(CLASS_VI),
            "hiệu (điểm %)": [fmt(v, 2, sign=True) for v in rows["diff_pp"]],
            "CI Holm": [f"[{fmt(lo, 2)}; {fmt(hi, 2)}]" for lo, hi in zip(rows["holm_ci_lo_pp"], rows["holm_ci_hi_pp"])],
            "kết luận": rows["status_text"],
        }), hide_index=True, width="stretch")
        ui.llm_box(b, "context_cell", hit[0])
    ui.footer(b)
