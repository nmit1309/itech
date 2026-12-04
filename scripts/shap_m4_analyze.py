"""
SHAP M4, analyze step (3a-3e of configs/shap_plan.yaml) — KHÁM PHÁ. Called by `python scripts/shap_m4.py analyze`.

Reads the raw SHAP of a completed compute run (info.json checks_pass, file sha256 checked). Writes aggregates
only to reports/shap/ (no per-possession hand label) and figures to paper/figures/shap_*.png.
3d reads the locked M4 predictions (sha256 vs preds_manifest.json) and final_label of the locked private join;
no model is loaded and no predict is called.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs" / "shap_plan.yaml"
PRIVATE_JOIN = ROOT / "outputs/3.5b/private/joined_predictions_labels.parquet"
PREDS = ROOT / "outputs/3.5b/preds"
REPORT_DIR = ROOT / "reports" / "shap"
FIG_DIR = ROOT / "paper" / "figures"
CLASS_COLORS = {"pick_and_roll": "#257de0", "isolation": "#f47230", "motion_offense": "#00b894",
                "fast_break": "#f2a600"}       # dataviz reference palette slots 1-4, validated on white
GROUP_COLORS = {"circular14": "#257de0", "noncircular7": "#f47230"}
DIVERGING = ["#257de0", "#efefef", "#ec4647"]  # low -> neutral -> high feature value
TEXT2 = "#666666"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ pure functions (tested)

def _outputs(sv: np.ndarray, k=None) -> np.ndarray:
    """All outputs (k None), one output (int) or a list of outputs (amendment 1: the 4 tactic outputs)."""
    if k is None:
        return sv
    return sv[:, :, [k]] if isinstance(k, (int, np.integer)) else sv[:, :, list(k)]


def global_importance(sv: np.ndarray, k=None) -> np.ndarray:
    """sv [n, F, C] -> [F]: mean over possessions of the sum over class outputs (all, or subset k) of |SHAP|."""
    return np.abs(_outputs(sv, k)).sum(axis=2).mean(axis=0)


def group_share(sv: np.ndarray, idx, k=None) -> float:
    """Share of total |SHAP| (over possessions and outputs, or output(s) k only) carried by features idx."""
    a = np.abs(_outputs(sv, k))
    tot = a.sum()
    return float(a[:, list(idx), :].sum() / tot) if len(idx) else 0.0


def direction(x: np.ndarray, phi: np.ndarray) -> float:
    """Spearman(feature value, SHAP); > 0: higher value raises the output. NaN when either side is constant."""
    if np.ptp(x) == 0 or np.ptp(phi) == 0:
        return float("nan")
    return float(spearmanr(x, phi).statistic)


def contrast(profile: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """profile [n, F]; mean(g1) - mean(g2) per feature (NaN row when a group is empty)."""
    if g1.sum() == 0 or g2.sum() == 0:
        return np.full(profile.shape[1], np.nan)
    return profile[g1].mean(axis=0) - profile[g2].mean(axis=0)


def stage2_uncertain_features() -> list:
    """M4 side of UNCERTAIN_PAIRS in scripts/analysis_35c.py (3.5c name matching), read without importing it."""
    tree = ast.parse((ROOT / "scripts/analysis_35c.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "UNCERTAIN_PAIRS":
            return sorted({t[1] for t in ast.literal_eval(node.value)})
    raise SystemExit("UNCERTAIN_PAIRS not found in scripts/analysis_35c.py")


# ------------------------------------------------------------------ loading

def load_run(run: Path, p):
    info = json.loads((run / "info.json").read_text(encoding="utf-8"))
    if not info.get("checks_pass"):
        raise SystemExit(f"NOT RUN: {run} checks did not pass")
    for name, h in info["files"].items():
        if sha256(run / name) != h:
            raise SystemExit(f"NOT RUN: {name} sha256 differs from info.json")
    classes = p["model"]["classes"]
    shap, pathdep, feats = {}, {}, {}
    for s in ("a", "b"):
        feats[s] = pd.read_parquet(run / f"features_{s}.parquet")
        for seed in p["model"]["seeds"]:
            for store, prefix in ((shap, "shap"), (pathdep, "shap_pathdep")):
                df = pd.read_parquet(run / f"{prefix}_{s}_s{seed}.parquet")
                names = [c for c in df.columns if c not in ("pipe_id", "set", "seed", "class", "expected_value")]
                parts = [df[df["class"] == c] for c in classes]
                ids = parts[0]["pipe_id"].to_numpy()
                if any((q["pipe_id"].to_numpy() != ids).any() for q in parts) or (feats[s]["pipe_id"].to_numpy() != ids).any():
                    raise SystemExit("NOT RUN: id order differs between classes or features")
                sv = np.stack([q[names].to_numpy() for q in parts], axis=2)
                ev = np.array([q["expected_value"].iloc[0] for q in parts])
                store[(s, seed)] = {"ids": ids, "sv": sv, "ev": ev}
    return info, names, shap, pathdep, feats


def gain_shares(p, names, seed):
    import pickle

    with open(ROOT / p["model"]["run_dir"].format(seed=seed) / p["model"]["file"], "rb") as f:
        booster = pickle.load(f).booster
    out = {}
    for kind in ("gain", "total_gain"):
        sc = booster.get_score(importance_type=kind)
        v = np.array([sc.get(f"f{i}", sc.get(n, 0.0)) for i, n in enumerate(names)], dtype=float)
        out[kind] = v / v.sum()
    return out


def locked_preds(p, seed):
    manifest = json.loads((PREDS / "preds_manifest.json").read_text(encoding="utf-8"))
    f = PREDS / f"M4_xgboost_all21_s{seed}.parquet"
    if sha256(f) != manifest["files"][f.name]["sha256"]:
        raise SystemExit(f"NOT RUN: {f.name} sha256 differs from preds_manifest.json")
    return pd.read_parquet(f, columns=["pipe_id", "pred"]).set_index("pipe_id")["pred"]


# ------------------------------------------------------------------ analyses

def part_3a(p, names, shap, pathdep, circ, unc):
    seeds = p["model"]["seeds"]
    t4 = [p["model"]["classes"].index(c) for c in p["model"]["tactic_classes"]]   # amendment 1
    imp = {(s, sd): global_importance(shap[(s, sd)]["sv"]) for s in ("a", "b") for sd in seeds}
    imp4 = {(s, sd): global_importance(shap[(s, sd)]["sv"], t4) for s in ("a", "b") for sd in seeds}
    imp_pd = {sd: global_importance(pathdep[("a", sd)]["sv"]) for sd in seeds}
    gains = {sd: gain_shares(p, names, sd) for sd in seeds}
    t = pd.DataFrame({"feature": names, "group": ["circular14" if n in circ else "noncircular7" for n in names],
                      "stage2_uncertain_pair": [n in unc for n in names]})
    for s in ("a", "b"):
        m = np.stack([imp[(s, sd)] for sd in seeds])
        t[f"shap_{s}_mean"], t[f"shap_{s}_min"], t[f"shap_{s}_max"] = m.mean(0), m.min(0), m.max(0)
        t[f"rank_{s}"] = pd.Series(-m.mean(0)).rank(method="min").astype(int).to_numpy()
        m4 = np.stack([imp4[(s, sd)] for sd in seeds])
        t[f"shap4_{s}_mean"], t[f"shap4_{s}_min"], t[f"shap4_{s}_max"] = m4.mean(0), m4.min(0), m4.max(0)
        t[f"rank4_{s}"] = pd.Series(-m4.mean(0)).rank(method="min").astype(int).to_numpy()
    for kind in ("gain", "total_gain"):
        g = np.stack([gains[sd][kind] for sd in seeds])
        t[f"{kind}_share_mean"], t[f"{kind}_share_min"], t[f"{kind}_share_max"] = g.mean(0), g.min(0), g.max(0)
    t["rank_gain"] = pd.Series(-t["gain_share_mean"]).rank(method="min").astype(int).to_numpy()
    t["pathdep_a_mean"] = np.stack([imp_pd[sd] for sd in seeds]).mean(0)
    t = t.sort_values("rank_a").reset_index(drop=True)
    rho = []
    for s in ("a", "b"):
        for x, y in combinations(seeds, 2):
            rho.append({"comparison": "seed_pair", "set": s, "seed": f"{x}-{y}",
                        "spearman": spearmanr(imp[(s, x)], imp[(s, y)]).statistic})
    for sd in seeds:
        rho.append({"comparison": "shap_vs_gain", "set": "a", "seed": str(sd),
                    "spearman": spearmanr(imp[("a", sd)], gains[sd]["gain"]).statistic})
        rho.append({"comparison": "shap_vs_total_gain", "set": "a", "seed": str(sd),
                    "spearman": spearmanr(imp[("a", sd)], gains[sd]["total_gain"]).statistic})
        rho.append({"comparison": "interventional_vs_pathdep", "set": "a", "seed": str(sd),
                    "spearman": spearmanr(imp[("a", sd)], imp_pd[sd]).statistic})
        rho.append({"comparison": "set_a_vs_set_b", "set": "a-b", "seed": str(sd),
                    "spearman": spearmanr(imp[("a", sd)], imp[("b", sd)]).statistic})
        for s in ("a", "b"):
            rho.append({"comparison": "all5_vs_tactic4", "set": s, "seed": str(sd),
                        "spearman": spearmanr(imp[(s, sd)], imp4[(s, sd)]).statistic})
    return t, pd.DataFrame(rho)


def part_3b(p, names, shap, feats):
    seeds, classes = p["model"]["seeds"], p["model"]["classes"]
    X = feats["a"][names].to_numpy()
    rows = []
    for k, c in enumerate(classes):
        mabs = np.stack([np.abs(shap[("a", sd)]["sv"][:, :, k]).mean(0) for sd in seeds])
        dirs = np.stack([[direction(X[:, j], shap[("a", sd)]["sv"][:, j, k]) for j in range(len(names))]
                         for sd in seeds])
        order = np.argsort(-mabs.mean(0))[: p["analyses"]["per_class"]["top_k"]]
        for r, j in enumerate(order, 1):
            d = float(np.nanmean(dirs[:, j]))
            rows.append({"class": c, "rank": r, "feature": names[j], "mean_abs_shap": mabs[:, j].mean(),
                         "min_seed": mabs[:, j].min(), "max_seed": mabs[:, j].max(), "direction_spearman": d,
                         "direction": "cao → tăng" if d > 0 else "cao → giảm"})
    return pd.DataFrame(rows)


def part_3c(p, names, shap, circ, unc, exact):
    seeds, classes = p["model"]["seeds"], p["model"]["classes"]
    groups = {"circular14": [i for i, n in enumerate(names) if n in circ],
              "noncircular7": [i for i, n in enumerate(names) if n not in circ],
              "stage2_exact": [i for i, n in enumerate(names) if n in exact],
              "stage2_uncertain_pairs": [i for i, n in enumerate(names) if n in unc]}
    rows = []
    for s in ("a", "b"):
        t4 = [classes.index(c) for c in p["model"]["tactic_classes"]]   # amendment 1
        for out_name, k in [("all", None), ("tactic4", t4)] + [(c, i) for i, c in enumerate(classes)]:
            for g, idx in groups.items():
                v = np.array([group_share(shap[(s, sd)]["sv"], idx, k) for sd in seeds])
                rows.append({"set": s, "output": out_name, "group": g, "n_features": len(idx),
                             "share_mean": v.mean(), "share_min": v.min(), "share_max": v.max(),
                             "equal_split_share": len(idx) / len(names)})
    return pd.DataFrame(rows)


def part_3d(p, names, shap):
    seeds, classes = p["model"]["seeds"], p["model"]["classes"]
    labels = pd.read_parquet(PRIVATE_JOIN, columns=["pipe_id", "final_label", "in_E-main"]).set_index("pipe_id")
    k = {c: i for i, c in enumerate(classes)}
    per_seed, diffs, extra = [], {"isolation": [], "motion_vs_pnr": []}, {}
    for sd in seeds:
        e = shap[("b", sd)]
        ids, sv = e["ids"], e["sv"]
        y = labels.loc[ids, "final_label"].to_numpy()
        if not labels.loc[ids, "in_E-main"].all():
            raise SystemExit("NOT RUN: set b contains a possession outside E-main")
        pred = locked_preds(p, sd).loc[ids].to_numpy()
        iso = y == "isolation"
        g1, g2 = iso & (pred == "isolation"), iso & (pred != "isolation")
        diffs["isolation"].append(contrast(sv[:, :, k["isolation"]], g1, g2))
        per_seed.append({"contrast": "isolation", "seed": sd, "group1": "isolation đoán đúng", "n1": int(g1.sum()),
                         "group2": "isolation đoán sai", "n2": int(g2.sum())})
        extra[f"isolation_wrong_pred_counts_s{sd}"] = pd.Series(pred[g2]).value_counts().to_dict()
        mo = y == "motion_offense"
        h1, h2 = mo & (pred == "pick_and_roll"), mo & (pred == "motion_offense")
        prof = sv[:, :, k["pick_and_roll"]] - sv[:, :, k["motion_offense"]]
        diffs["motion_vs_pnr"].append(contrast(prof, h1, h2))
        per_seed.append({"contrast": "motion_vs_pnr", "seed": sd, "group1": "motion đoán thành pick_and_roll",
                         "n1": int(h1.sum()), "group2": "motion đoán đúng", "n2": int(h2.sum())})
    top = []
    for c, lst in diffs.items():
        m = np.stack(lst)
        mean = np.nanmean(m, axis=0)
        for r, j in enumerate(np.argsort(-np.abs(mean))[:5], 1):
            top.append({"contrast": c, "rank": r, "feature": names[j], "diff_mean": mean[j],
                        "diff_min": np.nanmin(m[:, j]), "diff_max": np.nanmax(m[:, j]),
                        "n_seeds": int((~np.isnan(m[:, j])).sum())})
    return pd.DataFrame(per_seed), pd.DataFrame(top), extra, labels


# ------------------------------------------------------------------ figures

def _footer(fig, text, width=120):
    import textwrap
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(text, width)), fontsize=6.5, color=TEXT2, ha="left", va="bottom")


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", DIVERGING)


def fig_importance(t, path, foot):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=200)
    y = np.arange(len(t))[::-1]
    for g, col in GROUP_COLORS.items():
        m = t["group"] == g
        ax.barh(y[m], t.loc[m, "shap_a_mean"], height=0.62, color=col, edgecolor="white", linewidth=2,
                hatch=None if g == "circular14" else "//", label=f"{g} (test weak)")
    err = np.vstack([t["shap_a_mean"] - t["shap_a_min"], t["shap_a_max"] - t["shap_a_mean"]])
    ax.errorbar(t["shap_a_mean"], y, xerr=err, fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
    ax.scatter(t["shap_b_mean"], y, marker="D", s=22, facecolor="white", edgecolor="#191919", linewidth=1,
               zorder=3, label="E-main (trung bình 3 seed)")
    ax.set_yticks(y, [f"{f}{' *' if u else ''}" for f, u in zip(t["feature"], t["stage2_uncertain_pair"])], fontsize=7)
    ax.set_xlabel("mean |SHAP| (log-odds, cộng 5 đầu ra), trung bình 3 seed, thanh = min–max seed", fontsize=8)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title("M4 xgboost all21: độ quan trọng SHAP toàn cục (KHÁM PHÁ)\n* = đặc trưng M4 trong cặp không chắc với luật gợi ý Stage 2",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _footer(fig, foot, width=95)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def _swarm_y(v, width=0.4, bins=60):
    lo, hi = v.min(), v.max()
    b = np.clip(((v - lo) / (hi - lo + 1e-12) * bins).astype(int), 0, bins - 1)
    off = np.zeros(len(v))
    cnt = np.bincount(b, minlength=bins)
    top = max(cnt.max(), 1)
    for i in np.unique(b):
        idx = np.where(b == i)[0]
        n = len(idx)
        spread = width * n / top
        off[idx] = np.linspace(-spread, spread, n) if n > 1 else 0.0
        np.random.default_rng(int(i)).shuffle(off[idx])
    return off


def fig_beeswarm(names_ordered, names, sv, X, classes, path, foot):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    tactic = [c for c in classes if c in CLASS_COLORS]
    fig, axes = plt.subplots(2, 2, figsize=(11, 11), dpi=200, sharey=True)
    col = {n: i for i, n in enumerate(names)}
    cm = _cmap()
    for ax, c in zip(axes.ravel(), tactic):
        k = classes.index(c)
        for r, f in enumerate(names_ordered):
            j = col[f]
            v = sv[:, j, k]
            x = X[:, j]
            pct = pd.Series(x).rank(pct=True).to_numpy()
            ax.scatter(v, len(names_ordered) - 1 - r + _swarm_y(v), c=pct, cmap=cm, vmin=0, vmax=1, s=2.5,
                       linewidths=0, rasterized=True)
        ax.axvline(0, color="#999999", linewidth=0.6)
        ax.set_title(c, fontsize=9, color="#191919")
        ax.grid(axis="x", color="#eeeeee", linewidth=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("SHAP (log-odds của lớp)", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0, 0].set_yticks(range(len(names_ordered))[::-1], names_ordered, fontsize=6.5)
    axes[1, 0].set_yticks(range(len(names_ordered))[::-1], names_ordered, fontsize=6.5)
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=cm)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("giá trị đặc trưng (phân vị, thấp → cao)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("M4 xgboost all21, seed 42, test nhãn weak (n=1763): SHAP theo lớp chiến thuật (KHÁM PHÁ)", fontsize=10)
    fig.subplots_adjust(left=0.2, right=0.88, top=0.94, bottom=0.06, hspace=0.18, wspace=0.06)
    _footer(fig, foot)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def fig_dependence(top3, names, sv, X, classes, path, foot):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=200, sharey=True)
    for ax, f in zip(axes, top3):
        j = names.index(f)
        for c, colr in CLASS_COLORS.items():
            ax.scatter(X[:, j], sv[:, j, classes.index(c)], s=3, color=colr, alpha=0.4, linewidths=0,
                       label=c, rasterized=True)
        ax.axhline(0, color="#999999", linewidth=0.6)
        ax.set_xlabel(f, fontsize=8)
        ax.grid(color="#eeeeee", linewidth=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("SHAP (log-odds của lớp)", fontsize=8)
    leg = axes[-1].legend(fontsize=7, frameon=False, markerscale=3, loc="best")
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.suptitle("Dependence: 3 đặc trưng đứng đầu (mean |SHAP|), seed 42, test nhãn weak (KHÁM PHÁ)", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    _footer(fig, foot)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def fig_waterfall(e, X, names, classes, pid, label, pred, path, foot):
    import matplotlib.pyplot as plt
    import shap
    i = int(np.where(e["ids"] == pid)[0][0])
    k = classes.index(pred)
    ex = shap.Explanation(values=e["sv"][i, :, k], base_values=e["ev"][k], data=X[i], feature_names=names)
    shap.plots.waterfall(ex, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7.5, 5.2)
    fig.set_dpi(200)
    ok = "đúng" if pred == label else "sai"
    fig.suptitle(f"{pid}: M4 s42 dự đoán {pred}, nhãn người {label} ({ok})\n"
                 f"đầu ra = log-odds lớp {pred} (KHÁM PHÁ)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    _footer(fig, foot, width=95)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ------------------------------------------------------------------ command

def cmd_analyze(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from smartcoach.training import weak_baselines as wb

    commit = wb.require_clean_tree()
    p = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    run = ROOT / args.run
    info, names, shap, pathdep, feats = load_run(run, p)
    circ = set(yaml.safe_load((ROOT / "configs/weak_baseline.yaml").read_text(encoding="utf-8"))["circular14"])
    manifest = json.loads((ROOT / "data/annotations/raw/stage3_input/handoff_manifest.json").read_text(encoding="utf-8"))
    exact = sorted(set(manifest["rule_features_used_by_suggestion_rule"]) & set(names))
    unc = stage2_uncertain_features()

    t3a, rho = part_3a(p, names, shap, pathdep, circ, unc)
    t3b = part_3b(p, names, shap, feats)
    t3c = part_3c(p, names, shap, circ, unc, exact)
    n3d, t3d, extra3d, labels = part_3d(p, names, shap)

    if REPORT_DIR.exists():
        shutil.rmtree(REPORT_DIR)
    REPORT_DIR.mkdir(parents=True)
    rnd = lambda df: df.round(4)  # noqa: E731
    rnd(t3a).to_csv(REPORT_DIR / "3a_global.csv", index=False, lineterminator="\n")
    rnd(rho).to_csv(REPORT_DIR / "3a_spearman.csv", index=False, lineterminator="\n")
    rnd(t3b).to_csv(REPORT_DIR / "3b_per_class.csv", index=False, lineterminator="\n")
    rnd(t3c).to_csv(REPORT_DIR / "3c_shares.csv", index=False, lineterminator="\n")
    n3d.to_csv(REPORT_DIR / "3d_groups.csv", index=False, lineterminator="\n")
    rnd(t3d).to_csv(REPORT_DIR / "3d_top.csv", index=False, lineterminator="\n")

    # reference gaps (read only): weak test M4 - M5 from the saved B0 test metrics, E-main from paired.csv
    def wt(m):
        return np.mean([json.loads((ROOT / f"runs/weak_baselines_35b_B0/runs/C5_xgboost_{m}_s{sd}/{wb.TEST_METRICS_FILE}")
                                   .read_text(encoding="utf-8"))["macro_f1"] for sd in p["model"]["seeds"]])
    paired = pd.read_csv(ROOT / "reports/3.5b/metrics/paired.csv")
    pr = paired[(paired["A"] == "M4_xgboost_all21") & (paired["B"] == "M5_xgboost_noncircular7")
                & (paired["subset"] == "E-main")].iloc[0]
    seeds = p["model"]["seeds"]
    summary = {
        "banner": p["banner"], "analyze_commit": commit, "compute_commit": info["git"]["commit"],
        "created": datetime.now().isoformat(timespec="seconds"), "shap_version": info["shap_version"],
        "run": args.run, "n_set_a": info["n"]["a"], "n_set_b": info["n"]["b"], "n_features": len(names),
        "n_circular": len(circ), "n_noncircular": len(names) - len(circ), "n_background": p["explainer"]["background"]["n"],
        "n_stage2_rule_features": len(manifest["rule_features_used_by_suggestion_rule"]),
        "stage2_exact_matches": exact, "stage2_uncertain_m4_features": unc, "n_stage2_uncertain_m4": len(unc),
        "check_max_abs_diff_prob_set_b": max(v["checks"]["b"]["max_abs_diff_vs_locked_prob"] for v in info["seeds"].values()),
        "weak_test_gap_m4_minus_m5": round(float(wt("all21") - wt("noncircular7")), 4),
        "weak_test_m4_macro_f1": round(float(wt("all21")), 4), "weak_test_m5_macro_f1": round(float(wt("noncircular7")), 4),
        "emain_gap_m4_minus_m5": float(pr["diff"]),
        "seed_pair_spearman_min": {s: round(float(rho[(rho.comparison == "seed_pair") & (rho.set == s)]["spearman"].min()), 4)
                                   for s in ("a", "b")},
        "isolation_wrong_pred_counts": extra3d,
        "expected_value_s42": info["seeds"]["42"]["expected_value"],
    }
    (REPORT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cc = info["git"]["commit"][:7]
    src = f"{args.run}/shap_a_s{{s}}.parquet (compute @ {cc}) · scripts/shap_m4_analyze.py @ {commit[:7]} · KHÁM PHÁ: nhãn weak, không nhân quả"
    classes = p["model"]["classes"]
    fig_importance(t3a, FIG_DIR / "shap_importance_global.png", src.format(s="{42,43,44}") + " · ◇ = shap_b_s*.parquet")
    Xa = feats["a"][names].to_numpy()
    fig_beeswarm(t3a["feature"].tolist(), names, shap[("a", 42)]["sv"], Xa, classes,
                 FIG_DIR / "shap_beeswarm_global.png", src.format(s=42))
    top3 = t3a["feature"].tolist()[:3]
    fig_dependence(top3, names, shap[("a", 42)]["sv"], Xa, classes, FIG_DIR / "shap_dependence_top3.png", src.format(s=42))
    wf = p["analyses"]["figures"]["waterfall"]
    pred42 = locked_preds(p, 42)
    Xb = feats["b"][names].to_numpy()
    for tag, pid in wf["possessions"].items():
        fig_waterfall(shap[("b", 42)], Xb, names, classes, pid, labels.loc[pid, "final_label"], pred42.loc[pid],
                      FIG_DIR / f"shap_waterfall_{tag}.png",
                      f"{args.run}/shap_b_s42.parquet (compute @ {cc}) · outputs/3.5b/preds/M4_xgboost_all21_s42.parquet · "
                      f"hình gốc outputs/3.5b/figures/ · @ {commit[:7]} · KHÁM PHÁ")
    figs = sorted(FIG_DIR.glob("shap_*.png"))
    (REPORT_DIR / "figures_sha256.txt").write_text("".join(f"{sha256(f)} *{f.relative_to(ROOT).as_posix()}\n" for f in figs),
                                                   encoding="utf-8")
    print(f"wrote {REPORT_DIR.relative_to(ROOT)} and {len(figs)} figures")
    return 0
