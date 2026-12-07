"""Xem possession (Giai đoạn 4B). Chỉ gọi hàm; logic ở src/smartcoach/dashboard/."""

import pandas as pd
import streamlit as st

from smartcoach.dashboard import plots, text, ui
from smartcoach.dashboard.data import CLASSES5, TACTICS4
from smartcoach.dashboard.view import CLASS_VI, class_caveat, fmt, fmt_clock, prediction, trajectory, waterfall_items

b = ui.page(text.POSS_TITLE)
if b is not None:
    g = b.get_number
    P = b.possessions
    with st.sidebar:
        scope = st.radio("Tập", ["Demo", "Tất cả"], key="scope", horizontal=True)
        pool = P[P["in_demo"]] if scope == "Demo" else P
        game = st.selectbox("Trận", sorted(pool["game_id"].unique()), key="game")
        pool = pool[pool["game_id"] == game]
        pred_col = pool["pred_source"].map({"M4 B0": "m4b0_pred5"}).fillna("oof_pred5")
        pool = pool.assign(pred=[r[c] for (_, r), c in zip(pool.iterrows(), pred_col)])
        cls = st.selectbox("Lớp được model phân loại", ["(tất cả)"] + [c for c in CLASSES5 if c in set(pool["pred"])],
                           key="cls", format_func=lambda c: CLASS_VI.get(c, c))
        if cls != "(tất cả)":
            pool = pool[pool["pred"] == cls]
        if pool["human_label"].notna().any():
            ok = st.selectbox("So với nhãn người (chỉ pha có nhãn)", ["(tất cả)", "khớp", "không khớp"], key="agree")
            if ok != "(tất cả)":
                lab = pool[pool["human_label"].notna()]
                pool = lab[(lab["pred"] == lab["human_label"]) == (ok == "khớp")]
        if pool.empty:
            st.info("Không có possession nào khớp bộ lọc.")
            st.stop()
        pid = st.selectbox("Possession", list(pool["possession_id"]), key="possession")

    row = P.set_index("possession_id").loc[pid]
    pr = prediction(row)
    left, right = st.columns([3, 2])
    with left:
        traj, holder = trajectory(b, pid)
        st.plotly_chart(plots.court_animation(traj, holder), width="stretch", key="court")
        st.caption(text.LEGEND_NOTE)
        if b.direction_normalized:
            st.caption(text.POSS_DIRECTION)
        st.caption(f"Trận {row['game_id']} · hiệp {int(row['quarter'])} · đồng hồ {fmt_clock(row['game_clock_start'])}"
                   f" · {int(row['T'])} frame")
        if row["interp_ratio"] > 0:
            st.caption(text.POSS_INTERP.format(pct=fmt(row["interp_ratio"] * 100, 1, pct=True)))
    with right:
        st.markdown(text.POSS_LABEL.format(cls=CLASS_VI[pr["pred5"]]))
        st.caption(text.POSS_SOURCE.format(source=pr["source"]))
        st.caption(text.POSS_NOT_TRUTH)
        if pr["pred5"] == "ambiguous":
            st.caption(text.POSS_FORCED.format(cls=CLASS_VI[pr["pred4"]]))
        probs = pd.DataFrame({"lớp": [CLASS_VI[c] for c in CLASSES5],
                              "xác suất": [fmt(pr["probs"][c], 2) for c in CLASSES5]})
        st.dataframe(probs, hide_index=True, width="stretch")
        for shown in {pr["pred5"], pr["pred4"]}:
            cav = class_caveat(shown, g)
            if cav:
                st.warning(cav)
        if isinstance(row["human_label"], str):
            verdict = "khớp" if row["human_label"] == pr["pred5"] else "không khớp"
            st.info(text.POSS_HUMAN.format(cls=CLASS_VI[row["human_label"]], verdict=verdict))
        if row["weak_rule_empty"]:
            st.caption(text.FLAG_RULE_EMPTY)
        if row["excluded_from_fit"]:
            st.caption(text.FLAG_EXCLUDED)

    wf = waterfall_items(b, pid)
    if wf is None:
        st.info(text.SHAP_NONE)
    else:
        rest = text.SHAP_REST.format(n=wf["n_rest"])
        st.plotly_chart(plots.shap_waterfall(wf, rest, text.SHAP_TITLE.format(cls=CLASS_VI[wf["class"]])),
                        width="stretch", key="shap")
        st.caption(text.SHAP_NOTE)
        st.dataframe(pd.DataFrame({
            "đặc trưng": [it["vi_name"] for it in wf["items"]],
            "giá trị": [f"{fmt(it['value'], it['decimals'])} {it['unit']}" for it in wf["items"]],
            text.LEVEL_COLUMN: [it["level"] for it in wf["items"]],
            "SHAP": [fmt(it["shap"], 2, sign=True) for it in wf["items"]],
            "nhóm": [it["group"] for it in wf["items"]],
        }), hide_index=True, width="stretch",
            column_config={text.LEVEL_COLUMN: st.column_config.TextColumn(help=text.LEVEL_HELP)})

    if wf is not None:
        ui.llm_box(b, "possession", pid)
