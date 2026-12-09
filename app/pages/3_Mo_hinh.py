"""Về mô hình (Giai đoạn 4B). Không có ô LLM ở trang này. Chỉ gọi hàm."""

import json

import pandas as pd
import streamlit as st

from smartcoach.dashboard import text, ui
from smartcoach.dashboard.bundle import BundleError
from smartcoach.dashboard.data import TACTICS4
from smartcoach.dashboard.view import CLASS_VI, fmt, model_page_file

b = ui.page(text.MODEL_TITLE)
if b is not None:
    g = b.get_number

    st.subheader(text.MODEL_CIRC)
    c = st.columns(3)
    with c[0]:
        ui.card("Trên test weak", "all21 − noncircular7: **{r5_gap_weak_test}**", g)
    with c[1]:
        ui.card("Trên nhãn người", "all21 − noncircular7: **{r5_gap_human}** [{r5_gap_human_ci_lo}; "
                "{r5_gap_human_ci_hi}]", g)
    with c[2]:
        ui.card("SHAP", "circular14 mang **{r5_shap_circular14_share}** |SHAP| (chia đều: "
                "{r5_shap_equal_split_share})", g)

    st.subheader(text.MODEL_RANK)
    ui.card("Spearman", "mọi cặp model × seed: **{r6_spearman_all}**; bỏ M1: **{r6_spearman_without_m1}** "
            "[{r6_spearman_without_m1_ci_lo}; {r6_spearman_without_m1_ci_hi}]", g)
    try:   # D50: a changed Mô hình file is refused (strip at the top), the rest of the page still runs
        pts = pd.read_csv(model_page_file(b, "reports/3.5c/run1/1c_points.csv"))
        st.dataframe(pd.DataFrame({
            "model": pts["model"], "seed": pts["seed"].astype(int).astype(str),
            "macro-F1 test weak": [fmt(v, 3) for v in pts["weak_test_macro_f1"]],
            "hạng test weak": pts["rank_weak"].astype(str),
            "macro-F1 nhãn người": [fmt(v, 3) for v in pts["emain_macro_f1"]],
            "hạng nhãn người": pts["rank_emain"].astype(str),
        }), hide_index=True, width="stretch")

        st.subheader(text.MODEL_WEAK_CLASS)
        sm = pd.read_csv(model_page_file(b, "reports/3.5b/metrics/summary.csv"))
        m4 = sm[(sm["model"] == "M4_xgboost_all21") & (sm["subset"] == "E-main") & (sm["group"] == "registered")].iloc[0]
        st.dataframe(pd.DataFrame({
            "lớp": [CLASS_VI[t] for t in TACTICS4],
            "F1 của M4 trên E-main (trung bình ba seed)": [fmt(m4[f"f1_{t}_mean"], 3) for t in TACTICS4],
        }), hide_index=True, width="stretch")

        st.subheader(text.MODEL_CONF)
        corr = json.loads(model_page_file(b, "reports/3d2/summary.json").read_text(encoding="utf-8"))["correction"]
        cm = pd.DataFrame(corr["confusion_counts"], index=[f"người: {CLASS_VI[t]}" for t in TACTICS4],
                          columns=[f"model: {CLASS_VI[t]}" for t in TACTICS4]).astype(int).astype(str)
        st.dataframe(cm, width="stretch")
        st.caption(text.MODEL_CONF_NOTE)
        st.image(str(model_page_file(b, "paper/figures/confusion_best.png")))
        st.caption(text.fill(text.MODEL_CONF_FIG, g))

        st.subheader(text.MODEL_SHAP)
        st.caption(text.SHAP_NOTE)
        st.image(str(model_page_file(b, "paper/figures/shap_importance_global.png")))
        st.image(str(model_page_file(b, "paper/figures/shap_beeswarm_global.png")))
        pc = pd.read_csv(model_page_file(b, "reports/shap/3b_per_class.csv"))
        top = pc[pc["rank"] <= 5]
        st.dataframe(pd.DataFrame({
            "lớp": top["class"].map(CLASS_VI), "hạng": top["rank"].astype(str),
            "đặc trưng": top["feature"].map(lambda f: text.feature_name(f, b.features[f]["vi_name"])),
            "nhóm": top["feature"].map(lambda f: b.features[f]["group"]),
            "trung bình |SHAP|": [fmt(v, 3) for v in top["mean_abs_shap"]], "chiều": top["direction"],
        }), hide_index=True, width="stretch")
    except BundleError:
        st.info(text.STALE_SECTION)
    ui.footer(b)
