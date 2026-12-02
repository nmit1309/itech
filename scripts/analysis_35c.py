"""
Phase 3.5c: extra analyses from the 23 LOCKED prediction files of 3.5b. No model is loaded or called.

KHÁM PHÁ, thiết kế sau khi thấy kết quả 3.5b. Every table carries that banner.
annotation=split_with_cross_review (preregistration, Sửa đổi 3): rows 1-150 by annotator A, 151-300 by B,
each reviewed by the other; no two independent labels per possession, so no kappa. TẠM THỜI.

  python scripts/analysis_35c.py --out outputs/3.5c/run1

Inputs (read only): outputs/3.5b/preds/* (sha256 checked against preds_manifest.json), the hand labels
(configs/eval_manual_35b.yaml labels_file, sha256 checked), configs/eval_sets_3.5b.yaml (id hashes checked),
data/real/weak_labels.csv (3.4c class scores, for forced-choice M3 only), handoff_manifest.json (rule
feature names), and the saved weak-test numbers test_metrics.json of the B0 runs (no test is re-read).

1a  ambiguous split: coverage, macro-F1 on committed rows, forced-choice macro-F1 (argmax over the 4
    tactic probabilities); M3 forced = argmax of 3.4c class scores where defined; paired bootstrap by game.
1b  all21 - noncircular7 on E-annA / E-annB with CI; M4 features vs Stage 2 rule features by name.
1c  weak test (B0) vs E-main per model x seed; Spearman with bootstrap CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.config import load_config  # noqa: E402
from smartcoach.evaluation import manual_eval as me  # noqa: E402
from smartcoach.training import weak_baselines as wb  # noqa: E402

import evaluate_stage2_single as ev  # noqa: E402

BANNER = ("KHÁM PHÁ, thiết kế sau khi thấy kết quả 3.5b · annotation=split_with_cross_review · TẠM THỜI · "
          "tính từ 23 file dự đoán đã khóa, không gọi model")
RENAME = {"E-careful": "E-annA", "E-fast": "E-annB"}       # Sửa đổi 3
SUBSETS = ["E-main", "E-annA", "E-annB"]
TACTICS = me.TACTICS4
PROB = [f"prob_{c}" for c in TACTICS]
SCORE = [f"score_{c}" for c in TACTICS]
MODELS = ["M1_majority", "M2_xgboost_T_only", "M3_weak_rule", "M4_xgboost_all21", "M5_xgboost_noncircular7",
          "M6_lstm_resample32_h64_e40", "X_xgboost_circular14", "X_lstm_raw_h64_e40"]
# saved weak-test numbers of the same checkpoints (B0); read from disk, no test is evaluated here
WEAK_TEST = {
    "M1_majority": "runs/weak_baselines_35b_B0/runs/C5_majority_all21_s{s}",
    "M2_xgboost_T_only": "runs/weak_baselines_35b_B0/runs/C5_xgboost_T_only_s{s}",
    "M4_xgboost_all21": "runs/weak_baselines_35b_B0/runs/C5_xgboost_all21_s{s}",
    "M5_xgboost_noncircular7": "runs/weak_baselines_35b_B0/runs/C5_xgboost_noncircular7_s{s}",
    "M6_lstm_resample32_h64_e40": "runs/stage35b_B0_convergence/runs/C5_lstm_resample32_h64_e40_s{s}",
    "X_xgboost_circular14": "runs/weak_baselines_35b_B0/runs/C5_xgboost_circular14_s{s}",
    "X_lstm_raw_h64_e40": "runs/stage35b_B0_raw/runs/C5_lstm_raw_h64_e40_s{s}",
}
# 1b: candidate pairs of DIFFERENT names, written before any number was computed. Not a match by name.
UNCERTAIN_PAIRS = [
    ("n_handler_changes", "nearest_player_switches", "cả hai đếm số lần người gần bóng / người giữ bóng đổi"),
    ("n_handlers", "nearest_player_switches", "số người giữ bóng khác nhau so với số lần đổi"),
    ("duration_sec", "ball_path_length", "ball_path_length tương quan 0,93 với T (3.4b)"),
    ("off_speed", "nearest_player_speed_mean", "tốc độ tấn công trung bình so với tốc độ người gần bóng"),
    ("t_to_frontcourt", "ball_longitudinal_displacement", "thời gian qua nửa sân so với quãng dọc sân của bóng"),
    ("ball_x_start", "ball_longitudinal_displacement", "vị trí dọc sân lúc đầu so với quãng dọc sân"),
    ("frac_time_frontcourt", "ball_longitudinal_displacement", "tỉ lệ thời gian ở nửa sân trên so với quãng dọc"),
    ("n_screens", "offense_min_pair_distance_min", "khoảng chắn cần hai cầu thủ tấn công đứng gần nhau"),
    ("offball_speed", "nearest_player_speed_mean", "tốc độ người không bóng so với tốc độ người gần bóng"),
]


def mf1(true, pred):
    """4-class macro-F1 on rows whose true label is a tactic (others in pred = wrong)."""
    keep = np.isin(true, TACTICS)
    t, p = me.encode(true[keep], TACTICS), me.encode(pred[keep], TACTICS)
    return float(me.scores_from_confusion(me.confusion(t, p, len(TACTICS)))["macro_f1"]), int(keep.sum())


def f1_class(true, pred, cls):
    keep = np.isin(true, TACTICS)
    t, p = me.encode(true[keep], TACTICS), me.encode(pred[keep], TACTICS)
    return float(me.scores_from_confusion(me.confusion(t, p, len(TACTICS)))["f1"][TACTICS.index(cls)])


def load_inputs(cfg):
    manifest, frames = ev.load_frozen(cfg)                       # sha256 of every file checked
    if ev.sha256(ROOT / cfg["labels_file"]) != cfg["labels_sha256"]:
        raise SystemExit("labels sha256 differs")
    labels = pd.read_parquet(ROOT / cfg["labels_file"])[["possession_id", "final_label", "row_order"]]
    base = next(iter(frames.values()))[["pipe_id", "stage1_id", "game_id"]]
    base = base.merge(labels, left_on="stage1_id", right_on="possession_id", how="left").drop(columns="possession_id")
    true = np.where(base["final_label"] == ev.UNCLEAR, me.OTHER, base["final_label"]).astype(object)
    sets = ev.eval_sets(cfg, base["pipe_id"])                   # id hashes checked
    pid = base["pipe_id"].to_numpy()
    masks = {RENAME.get(k, k): np.isin(pid, list(v)) for k, v in sets.items()}
    masks["E-main"] = masks.pop("E-all-matched")
    assert masks["E-main"].sum() == 217
    for (model, seed), df in frames.items():
        frames[(model, seed)] = df.set_index("pipe_id").reindex(pid)
    return manifest, frames, base, true, masks


def seeds_of(frames, model):
    return sorted((k for k in frames if k[0] == model), key=lambda k: (k[1] is None, k[1]))


# ---------------------------------------------------------------- 1a

def forced_from_probs(df):
    return np.array(TACTICS, dtype=object)[df[PROB].to_numpy().argmax(axis=1)]


def m3_forced(base, weak_path):
    w = pd.read_csv(weak_path, usecols=["possession_id", "label"] + SCORE, dtype={"possession_id": str})
    w = w.set_index("possession_id").reindex(base["pipe_id"])
    s = w[SCORE].to_numpy(dtype=float)
    top = s.max(axis=1)
    n_top = (s == top[:, None]).sum(axis=1)
    defined = (top > 0) & (n_top == 1)
    forced = np.where(defined, np.array(TACTICS, dtype=object)[s.argmax(axis=1)], "undefined").astype(object)
    return forced, defined, w["label"].to_numpy(dtype=object), {"all_zero": int((top <= 0).sum()),
                                                                "tie_above_zero": int(((top > 0) & (n_top > 1)).sum())}


def part_1a(frames, base, true, masks, b, weak_path):
    rows, forced_preds = [], {}
    m3f, m3_def, m3_label, m3_info = m3_forced(base, weak_path)
    for model in MODELS:
        for key in seeds_of(frames, model):
            df = frames[key]
            pred = df["pred"].to_numpy(dtype=object)
            if model == "M3_weak_rule":
                # consistency: the locked M3 prediction is the 3.4c label of weak_labels.csv
                assert (pred == m3_label).all(), "locked M3 predictions differ from weak_labels.csv"
                fp = m3f
            else:
                fp = forced_from_probs(df)
            forced_preds[key] = fp
            for subset in SUBSETS:
                m = masks[subset]
                t, p, f = true[m], pred[m], fp[m]
                tac = np.isin(t, TACTICS)
                commit = p != "ambiguous"
                r = {"model": model, "seed": key[1], "subset": subset, "n": int(tac.sum()),
                     "coverage": float(commit[tac].mean()),
                     "n_committed": int((commit & tac).sum())}
                r["macro_f1_registered"] = mf1(t, p)[0]
                r["macro_f1_committed"] = mf1(t[commit], p[commit])[0] if (commit & tac).any() else float("nan")
                if model == "M3_weak_rule":
                    d = m3_def[m]
                    r["forced_defined_share"] = float(d[tac].mean())
                    r["macro_f1_forced"] = mf1(t, f)[0]                      # undefined counts as wrong
                    r["macro_f1_forced_defined_only"] = mf1(t[d], f[d])[0]
                    r["n_forced_defined"] = int((d & tac).sum())
                else:
                    r["forced_defined_share"] = 1.0
                    r["macro_f1_forced"] = mf1(t, f)[0]
                    r["macro_f1_forced_defined_only"] = r["macro_f1_forced"]
                    r["n_forced_defined"] = r["n"]
                r["f1_isolation_registered"] = f1_class(t, p, "isolation")
                r["f1_isolation_forced"] = f1_class(t, f, "isolation")
                rows.append(r)
    per_seed = pd.DataFrame(rows)
    num = [c for c in per_seed.columns if c not in ("model", "seed", "subset")]
    summ = per_seed.groupby(["subset", "model"], sort=False)[num].agg(["mean", "std"])
    summ.columns = [f"{a}_{s}" for a, s in summ.columns]
    summ = summ.reset_index()
    games = base["game_id"].to_numpy()
    paired = []
    m4 = [forced_preds[k] for k in seeds_of(frames, "M4_xgboost_all21")]
    m4_reg = [frames[k]["pred"].to_numpy(dtype=object) for k in seeds_of(frames, "M4_xgboost_all21")]
    m3_reg = frames[("M3_weak_rule", None)]["pred"].to_numpy(dtype=object)
    for subset in SUBSETS:
        m = masks[subset]
        for name, a, bb, extra in (
            ("registered (ambiguous = sai), tái lập 3.5b", m4_reg, [m3_reg], m),
            ("ép chọn; M3 không xác định = sai", m4, [m3f], m),
            ("ép chọn; chỉ possession M3 xác định", m4, [m3f], m & m3_def),
        ):
            res = me.paired_bootstrap_macro_f1(true[extra], [x[extra] for x in a], [x[extra] for x in bb],
                                               games[extra], b["n"], b["seed"], b["level"])
            paired.append({"subset": subset, "comparison": "M4 - M3", "variant": name, **res})
    return per_seed, summ, pd.DataFrame(paired), m3_info


# ---------------------------------------------------------------- 1b

def part_1b(frames, true, masks, base, b, cfg):
    games = base["game_id"].to_numpy()
    rows = []
    for subset in SUBSETS:
        m = masks[subset]
        for a, bb, kind in (("M4_xgboost_all21", "M5_xgboost_noncircular7", "đăng ký (M4 − M5)"),
                            ("X_xgboost_circular14", "M5_xgboost_noncircular7", "khám phá")):
            pa = [frames[k]["pred"].to_numpy(dtype=object)[m] for k in seeds_of(frames, a)]
            pb = [frames[k]["pred"].to_numpy(dtype=object)[m] for k in seeds_of(frames, bb)]
            res = me.paired_bootstrap_macro_f1(true[m], pa, pb, games[m], b["n"], b["seed"], b["level"])
            rows.append({"subset": subset, "A": a, "B": bb, "kind": kind, **res})
    gaps = pd.DataFrame(rows)
    manifest = json.loads((ROOT / "data/annotations/raw/stage3_input/handoff_manifest.json").read_text(encoding="utf-8"))
    rule = manifest["rule_features_used_by_suggestion_rule"]
    run_info = json.loads((ROOT / WEAK_TEST["M4_xgboost_all21"].format(s=42) / "run_info.json").read_text(encoding="utf-8"))
    m4 = run_info["feature_names"]
    circ = set(load_config(ROOT / "configs/weak_baseline.yaml")["circular14"])
    exact = sorted(set(rule) & set(m4))
    overlap = {"rule_features": rule, "m4_features": m4, "exact_name_matches": exact,
               "uncertain_pairs": [{"stage2_rule": r, "m4": f, "m4_in_circular14": f in circ, "why": why}
                                   for r, f, why in UNCERTAIN_PAIRS]}
    return gaps, overlap


# ---------------------------------------------------------------- 1c

def part_1c(frames, true, masks, b):
    m = masks["E-main"]
    rows = []
    for model, tmpl in WEAK_TEST.items():
        for key in seeds_of(frames, model):
            tm = json.loads((ROOT / tmpl.format(s=key[1]) / wb.TEST_METRICS_FILE).read_text(encoding="utf-8"))
            rows.append({"model": model, "seed": key[1], "weak_test_macro_f1": float(tm["macro_f1"]),
                         "emain_macro_f1": mf1(true[m], frames[key]["pred"].to_numpy(dtype=object)[m])[0]})
    t = pd.DataFrame(rows)
    rng = np.random.default_rng(b["seed"])
    out = {}
    for name, d in (("all_21", t), ("without_M1", t[t.model != "M1_majority"])):
        x, y = d["weak_test_macro_f1"].to_numpy(), d["emain_macro_f1"].to_numpy()
        rho = float(spearmanr(x, y).statistic)
        boots = []
        for _ in range(b["n"]):
            i = rng.integers(0, len(d), len(d))
            if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
                boots.append(spearmanr(x[i], y[i]).statistic)
        lo, hi = me.percentile_ci(np.array(boots), b["level"])
        out[name] = {"n_points": int(len(d)), "spearman": rho, "ci_lo": lo, "ci_hi": hi,
                     "bootstrap_unit": "model x seed point", "n_valid_reps": len(boots)}
    t["rank_weak"] = t["weak_test_macro_f1"].rank(ascending=False, method="min").astype(int)
    t["rank_emain"] = t["emain_macro_f1"].rank(ascending=False, method="min").astype(int)
    return t, out


def md(df, fmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                                       else ("" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/eval_manual_35b.yaml"))
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = Path(args.out)
    snap = wb.prepare_output_dir(out)                # git state recorded before out exists; out is gitignored
    cfg = load_config(args.config)
    b = cfg["bootstrap"]
    manifest, frames, base, true, masks = load_inputs(cfg)
    if len(frames) != 23:
        raise SystemExit(f"expected 23 locked files, got {len(frames)}")
    per_seed, summ, paired, m3_info = part_1a(frames, base, true, masks, b, ROOT / "data/real/weak_labels.csv")
    gaps, overlap = part_1b(frames, true, masks, base, b, cfg)
    t1c, rho = part_1c(frames, true, masks, b)

    per_seed.to_csv(out / "1a_per_seed.csv", index=False, encoding="utf-8")
    summ.to_csv(out / "1a_summary.csv", index=False, encoding="utf-8")
    paired.to_csv(out / "1a_paired.csv", index=False, encoding="utf-8")
    gaps.to_csv(out / "1b_gaps.csv", index=False, encoding="utf-8")
    t1c.to_csv(out / "1c_points.csv", index=False, encoding="utf-8")
    info = {"banner": BANNER, "git": snap, "preds_manifest_sha256": ev.sha256(ROOT / cfg["preds_dir"] / ev.MANIFEST),
            "labels_sha256": cfg["labels_sha256"], "weak_labels_sha256": ev.sha256(ROOT / "data/real/weak_labels.csv"),
            "n_locked_files": len(frames), "subset_n": {k: int(v.sum()) for k, v in masks.items()},
            "m3_forced_undefined": m3_info, "feature_overlap": overlap, "spearman_1c": rho, "bootstrap": b}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown for paper/ and the report
    keep = ["model", "n_mean", "coverage_mean", "n_committed_mean", "macro_f1_committed_mean", "macro_f1_committed_std",
            "macro_f1_registered_mean", "macro_f1_forced_mean", "macro_f1_forced_std", "forced_defined_share_mean",
            "macro_f1_forced_defined_only_mean", "f1_isolation_registered_mean", "f1_isolation_forced_mean"]
    parts = [f"> {BANNER}", f"> git: `{snap['state']}` · preds manifest sha256 `{info['preds_manifest_sha256'][:16]}…`", ""]
    for subset in SUBSETS:
        parts += [f"### 1a · {subset}", "", md(summ[summ.subset == subset][keep]), ""]
    parts += ["### 1a · paired bootstrap theo trận (9 cluster)", "",
              md(paired[["subset", "variant", "diff", "ci_lo", "ci_hi", "p_le_0", "n", "n_units"]]), ""]
    parts += ["### 1b · all21 − noncircular7", "", md(gaps[["subset", "kind", "diff", "ci_lo", "ci_hi", "p_le_0", "n", "n_units"]]), ""]
    parts += ["### 1c · test weak (B0) vs E-main", "", md(t1c), "", "```", json.dumps(rho, indent=1), "```"]
    (out / "tables_35c.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
