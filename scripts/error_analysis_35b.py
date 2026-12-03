"""
Phase 3.5b part C: error analysis of the best model on E-main, from the frozen predictions only.

single_annotator=true, TẠM THỜI. No model is loaded: reads outputs/3.5b/metrics/summary.csv (to name the best
registered model by E-main mean macro-F1), the private join written by evaluate_stage2_single.py score, and the
notes of the hand-label file for the A6 v2 tags. Aggregates go to outputs/3.5b/metrics/ (committed);
per-possession rows go to outputs/3.5b/private/ (gitignored). Illustrative figures skip the 60 possessions of
the blind pack, so the second annotator never sees a labeled picture of a pack possession.

Usage: python scripts/error_analysis_35b.py [--seed 35100]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.evaluation import manual_eval as me
from smartcoach.labeling.stage2 import NOTE_TAGS, has_note, tag_table

ROOT = Path(__file__).resolve().parents[1]
TAG_GROUPS = {
    "data": ["possession_cut_error", "player_id_error", "free_throw", "inbound", "handler_misassign"],
    "definition": ["early_offense", "two_phase", "pick_and_pop", "handoff", "post_up", "backcourt_time"],
    "screen_detector": ["screen_false_positive", "screen_missed"],
    "low_confidence": ["low_confidence"],
}
BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # dataviz sequential ramp


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/eval_manual_35b.yaml"))
    ap.add_argument("--seed", type=int, default=35100)
    ap.add_argument("--out-dir", default=None,
                    help="write every output under this dir (reproduce.sh) instead of paper/figures, outputs/3.5b")
    args = ap.parse_args()
    cfg = load_config(args.config)
    mdir, priv = ROOT / cfg["metrics_dir"], ROOT / cfg["private_dir"]
    figdir = ROOT / "outputs/3.5b/figures"
    paper_fig = ROOT / "paper/figures"
    out_mdir, out_priv = mdir, priv
    if args.out_dir:
        od = Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir
        figdir, paper_fig, out_mdir, out_priv = od / "figures", od / "paper_figures", od, od / "private"
        out_priv.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    summ = pd.read_csv(mdir / "summary.csv")
    reg = summ[(summ["group"] == "registered") & (summ["subset"] == "E-main")]
    best = reg.sort_values("macro_f1_mean", ascending=False).iloc[0]["model"]
    j = pd.read_parquet(priv / "joined_predictions_labels.parquet")
    seed_cols = [c for c in j.columns if c.startswith(best + "_s")] or [best]
    labels = pd.read_parquet(ROOT / cfg["labels_file"])[["possession_id", "note"]]
    j = j.merge(labels, left_on="stage1_id", right_on="possession_id", how="left").drop(columns="possession_id")
    tags = tag_table(j, NOTE_TAGS)
    j = pd.concat([j, tags], axis=1)
    j["has_note"] = has_note(j["note"])
    j["frac_correct"] = np.mean([(j[c] == j["final_label"]).to_numpy() for c in seed_cols], axis=0)
    e = j[j["in_E-main"]].copy()

    lines = [f"# Phần C: phân tích lỗi ({me.SINGLE_ANNOTATOR_BANNER})", "",
             f"Model tốt nhất (đăng ký, theo macro-F1 trung bình 3 seed trên E-main): **{best}**. "
             f"Đúng/sai tính theo tỉ lệ seed đúng (0, 1/3, 2/3, 1), không gộp seed. E-main n = {len(e)}, 9 trận.",
             "Ghi chú chỉ có ở dòng 1–150, nên mọi thẻ chỉ có nghĩa trong E-careful; dòng không ghi chú KHÔNG có nghĩa là không lỗi.", ""]

    # error rate by tag
    rows = []
    for t in NOTE_TAGS:
        m = e[t]
        if m.sum():
            rows.append({"thẻ": t, "n": int(m.sum()), "tỉ lệ đúng": float(e.loc[m, "frac_correct"].mean()),
                         "tỉ lệ sai": float(1 - e.loc[m, "frac_correct"].mean())})
    for name, m in (("có ghi chú, không thẻ", e["has_note"] & ~tags.loc[e.index].any(axis=1)),
                    ("không ghi chú (chủ yếu dòng 151–300)", ~e["has_note"]), ("toàn bộ E-main", e["has_note"] | True)):
        rows.append({"thẻ": name, "n": int(m.sum()), "tỉ lệ đúng": float(e.loc[m, "frac_correct"].mean()),
                     "tỉ lệ sai": float(1 - e.loc[m, "frac_correct"].mean())})
    by_tag = pd.DataFrame(rows)
    lines += ["## Tỉ lệ sai theo thẻ ghi chú (A6 v2), E-main", "", md(by_tag), ""]

    # per class x tag group (cut error, early offense)
    rows = []
    for c in me.TACTICS4:
        ec = e[e["final_label"] == c]
        for t in ("possession_cut_error", "early_offense"):
            for g, m in (("có thẻ", ec[t]), ("có ghi chú, không thẻ này", ec["has_note"] & ~ec[t]),
                         ("không ghi chú", ~ec["has_note"])):
                rows.append({"lớp (người)": c, "thẻ": t, "nhóm": g, "n": int(m.sum()),
                             "đồng ý model–người": float(ec.loc[m, "frac_correct"].mean()) if m.sum() else float("nan")})
    by_class = pd.DataFrame(rows)
    lines += ["## Đồng ý model–người theo lớp, tách theo thẻ possession_cut_error / early_offense", "",
              md(by_class), "", "Ô có n nhỏ (< 5) chỉ mang tính mô tả.", ""]

    # share of errors by tag group, within E-careful (the rows that have notes)
    ec = e[e["in_E-careful"]].copy()
    err = 1 - ec["frac_correct"]
    total = float(err.sum())
    rows = []
    assigned = np.zeros(len(ec), dtype=bool)
    for g, ts in TAG_GROUPS.items():
        m = ec[ts].any(axis=1).to_numpy()
        rows.append({"nhóm thẻ": g, "n possession": int(m.sum()), "lỗi kỳ vọng": float(err[m].sum()),
                     "tỉ trọng lỗi": float(err[m].sum() / total)})
        assigned |= m
    rows.append({"nhóm thẻ": "không thẻ nào", "n possession": int((~assigned).sum()), "lỗi kỳ vọng": float(err[~assigned].sum()),
                 "tỉ trọng lỗi": float(err[~assigned].sum() / total)})
    share = pd.DataFrame(rows)
    lines += [f"## Tỉ trọng lỗi theo nhóm thẻ, E-careful (n = {len(ec)}, lỗi kỳ vọng = {total:.2f})", "",
              "Một possession có thể thuộc nhiều nhóm nên tổng tỉ trọng có thể > 1. Nhóm `data` = giới hạn dữ liệu "
              "(cắt possession, ID, ném phạt/biên, gán handler); `definition` = ranh giới định nghĩa nhãn "
              "(early offense, hai giai đoạn, pick-and-pop, handoff, post-up, thời gian ở nửa sân sau); "
              "`screen_detector` = detector screen của Stage 2.", "", md(share), ""]

    # confusion figure (mean over seeds, E-main)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cols = me.TACTICS4 + ["ambiguous"]
    cm = np.mean([pd.crosstab(pd.Categorical(e["final_label"], me.TACTICS4), pd.Categorical(e[c], cols),
                              dropna=False).reindex(index=me.TACTICS4, columns=cols, fill_value=0).to_numpy()
                  for c in seed_cols], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("blue", BLUE), vmin=0, vmax=cm.max())
    for (r, c_), v in np.ndenumerate(cm):
        ax.text(c_, r, f"{v:.1f}", ha="center", va="center", fontsize=9,
                color="white" if v > 0.55 * cm.max() else "#1f2328")
    short = {"pick_and_roll": "PnR", "isolation": "iso", "motion_offense": "motion", "fast_break": "fast break",
             "ambiguous": "ambiguous"}
    ax.set_xticks(range(len(cols)), [short[c] for c in cols], fontsize=9)
    ax.set_yticks(range(4), [f"{short[c]} (n={int((e['final_label'] == c).sum())})" for c in me.TACTICS4], fontsize=9)
    ax.set_xlabel(f"dự đoán {best} (trung bình 3 seed)", fontsize=9)
    ax.set_ylabel("nhãn người", fontsize=9)
    ax.set_title("E-main, n=217, 9 trận · single_annotator=true · TẠM THỜI", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    paper_fig.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_fig / "confusion_best.png")
    plt.close(fig)

    # illustrative possessions (not in the blind pack)
    blind = set(pd.read_csv(ROOT / "data/annotations/blind_key/blind_key_v1.csv", dtype=str)["possession_id"])
    pool = e[~e["stage1_id"].isin(blind)]
    rng = np.random.default_rng(args.seed)
    picks = []
    for c in me.TACTICS4:
        for ok, cond in (("đúng", pool["frac_correct"] == 1), ("sai", pool["frac_correct"] == 0)):
            cand = pool[(pool["final_label"] == c) & cond]
            if len(cand):
                picks.append((cand.iloc[rng.integers(len(cand))], f"{c}, {ok}"))
    # two wrong cases with a note tag, in this fixed order until 10 figures (cut_error first)
    for t in ("possession_cut_error", "early_offense", "screen_false_positive", "low_confidence"):
        if len(picks) >= 10:
            break
        cand = pool[pool[t] & (pool["frac_correct"] == 0) & ~pool["stage1_id"].isin([p[0]["stage1_id"] for p in picks])]
        if len(cand):
            picks.append((cand.iloc[rng.integers(len(cand))], f"sai, thẻ {t}"))
    spec = importlib.util.spec_from_file_location("export_annotation_pack", ROOT / "scripts/export_annotation_pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with open(ROOT / "data/real/possessions_unlabeled.pkl", "rb") as f:
        by_id = {p.possession_id: p for p in pickle.load(f) if p.possession_id in set(x[0]["pipe_id"] for x in picks)}
    fps = load_config(ROOT / "configs/features.yaml")["fps"]
    fig_rows = []
    for i, (r, why) in enumerate(picks, 1):
        preds = "/".join(str(r[c]) for c in seed_cols)
        title = f"{r['pipe_id']} | người: {r['final_label']} | {best}: {preds}"
        name = f"{i:02d}_{r['pipe_id']}.png"
        mod.render_png(by_id[r["pipe_id"]].trajectory, title, figdir / name, fps)
        fig_rows.append({"file": f"outputs/3.5b/figures/{name}", "pipe_id": r["pipe_id"], "lý do chọn": why,
                         "nhãn người": r["final_label"], f"{best} (s42/s43/s44)": preds,
                         "thẻ": ", ".join(t for t in NOTE_TAGS if r[t]) or "—"})
    lines += [f"## {len(fig_rows)} possession minh họa (seed {args.seed}, ngoài 60 pha gói mù)", "",
              md(pd.DataFrame(fig_rows)), ""]

    out_md = out_mdir / "error_analysis.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump({"single_annotator": True, "best_model": best, "by_tag": by_tag.to_dict("records"),
               "by_class_tag": by_class.to_dict("records"), "error_share_E_careful": share.to_dict("records"),
               "confusion_mean_E_main": {"rows": me.TACTICS4, "cols": cols, "matrix": cm.tolist()},
               "figures": fig_rows}, open(out_mdir / "error_analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keep = ["pipe_id", "stage1_id", "game_id", "row_order", "final_label", "frac_correct", *seed_cols, *NOTE_TAGS]
    e[keep].to_csv(out_priv / "error_cases.csv", index=False, encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
