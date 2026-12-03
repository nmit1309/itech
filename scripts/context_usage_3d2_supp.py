"""
3d-2 supplement: answers to the reviewer's questions (prompt 3d-2b, section 1). DESCRIPTIVE / EXPLORATORY.

Reads the LOCKED 3d-2 outputs (reports/3d2/, sha256 checked against reports/3d2/output_sha256.txt) and the same
inputs as 3d-2 (tactic_oof sha256 checked, index, feature cache). Does NOT recompute the 8 registered comparisons,
does NOT read hand labels (the confusion matrix is the locked 4x4 count table of summary.json), does NOT touch the
blind pack, and does NOT write outputs/3d/context_usage.json.

  1a feature-loop check (prereg section feature_overlap) and weak-labeler clock check
  1b correction: condition number, negatives, 95% intervals (q: game bootstrap, M: row-wise multinomial)
  1c team check: n teams with an expectation, Spearman with a game-bootstrap interval
  1d global share table: OOF forced, OOF soft, weak (4 classes), human E-main (n = 160, locked confusion margins)
  1e EXPLORATORY, designed after the 3d-2 results: C1 without runs cut by the end of the period (clock end <= 1 s)

Usage (venv active, from smartcoach-model/, clean tree, under a minute):
  python scripts/context_usage_3d2_supp.py --out outputs/3d/<run>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.evaluation import context_supplement as cs
from smartcoach.evaluation import context_usage as cu
from smartcoach.evaluation import team_profile as tprof
from smartcoach.features import handcrafted
from smartcoach.labeling import weak as weakmod
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ROOT / "reports" / "3d2"
T = cu.TACTICS
N_DRAWS, SEED_GAMES, SEED_M = 2000, 3201, 3202
CONTEXT = ["quarter", "game_clock_start", "half", "shot_clock_start"]
# Deterministic transforms of a context variable that a feature name could be (none of them is a feature)
DETERMINISTIC = {"quarter": ["quarter", "period"], "half": ["half", "quarter"],
                 "game_clock_start": ["game_clock_start", "time_left", "game_clock"],
                 "shot_clock_start": ["shot_clock_start", "shot_clock"]}
CLOCK_RE = re.compile(r"clock|quarter|period|game_time|time_left", re.IGNORECASE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_locked(log):
    listing = (LOCKED / "output_sha256.txt").read_text(encoding="utf-8").splitlines()
    for line in listing:
        h, name = line.split()
        if sha256(LOCKED / name.lstrip("*")) != h:
            raise RuntimeError(f"locked 3d-2 output changed: {name}")
    log(f"locked 3d-2 outputs: sha256 ok ({len(listing)} files)")
    return json.loads((LOCKED / "summary.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 1a
def feature_loop(df, log):
    feats = load_config(ROOT / "configs" / "features.yaml")["possession_features"]
    rows = [{"context": c, "class": cs.overlap_class(c, feats, DETERMINISTIC)} for c in CONTEXT]
    hand_src = inspect.getsource(handcrafted)
    clock_in_features = sorted(set(m.group(0).lower() for m in CLOCK_RE.finditer(hand_src)))
    # numbers: Spearman of each context variable with each feature and with run length T
    c = _load_script("run_weak_baselines").load_data(load_config(ROOT / "configs" / "weak_baseline.yaml"),
                                                     need_trajectories=False)
    X = pd.DataFrame(c["X"], columns=c["feature_names"])
    X["possession_id"] = c["ids"]
    X["T_run_length"] = c["T"]
    m = df[["possession_id", "quarter", "game_clock_start", "shot_clock_start"]].merge(
        X, on="possession_id", how="left", validate="one_to_one")
    if m[feats].isna().any().any():
        raise RuntimeError("feature rows missing for some runs")
    m["half"] = (m["quarter"] >= 3).astype(int)
    sp = cs.spearman_table(m[CONTEXT], m[feats + ["T_run_length"]])
    pair = cs.spearman_table(m[["game_clock_start"]], m[["shot_clock_start"]])
    lt2 = m[m["game_clock_start"] < 120]
    pair_lt2 = cs.spearman_table(lt2[["game_clock_start"]], lt2[["shot_clock_start"]])
    weak_sig = list(inspect.signature(weakmod.label_possession).parameters)
    weak_src = inspect.getsource(weakmod)
    lab_keys = json.dumps(load_config(ROOT / "configs" / "labeling.yaml"))
    weak_clock = sorted(set(x.group(0).lower() for x in CLOCK_RE.finditer(weak_src + lab_keys)))
    res = {"features": feats, "n_features": len(feats), "classes": rows,
           "clock_tokens_in_feature_code": clock_in_features,
           "max_abs_spearman": {cv: sp[(sp["context"] == cv) & (sp["feature"] != "T_run_length")]
                                .assign(a=lambda d: d["spearman"].abs()).sort_values("a").iloc[-1][["feature", "spearman"]]
                                .to_dict() for cv in CONTEXT},
           "spearman_with_T": {cv: float(sp[(sp["context"] == cv) & (sp["feature"] == "T_run_length")]["spearman"].iloc[0])
                               for cv in CONTEXT},
           "game_clock_vs_shot_clock": {"all": float(pair["spearman"].iloc[0]), "n_all": int(pair["n"].iloc[0]),
                                        "lt2": float(pair_lt2["spearman"].iloc[0]), "n_lt2": int(pair_lt2["n"].iloc[0])},
           "weak_labeler": {"label_possession_inputs": weak_sig, "clock_tokens_in_rules_and_config": weak_clock}}
    log(f"1a: {len(feats)} features; overlap classes {[r['class'] for r in rows]}; clock tokens in feature code "
        f"{clock_in_features}; weak labeler inputs {weak_sig}, clock tokens {weak_clock}")
    return res, sp


# ---------------------------------------------------------------- 1b
def correction(summary, eng, log):
    corr = summary["correction"]
    counts = np.array(corr["confusion_counts"], float)
    q = np.array([corr["observed_forced_share"][t] for t in T])
    s, n = cu.per_game_sums(eng.gidx, np.ones(len(eng.df), bool), eng.forced, eng.G)
    q_draws = cu.boot_shares(s, n, eng.w)
    conf_draws = cs.resample_confusion(counts, N_DRAWS, SEED_M)
    tab = cs.correction_summary(counts, q, conf_draws, q_draws)
    cond = cs.condition_numbers(counts)
    point_locked = np.array([corr["corrected_share"][t] for t in T])
    if not np.allclose(tab["corrected"].to_numpy(), point_locked, atol=1e-12):
        raise RuntimeError("corrected point estimate differs from the locked summary.json")
    res = {"counts": counts.astype(int).tolist(), "n": int(counts.sum()), "row_sums": counts.sum(1).astype(int).tolist(),
           "col_sums": counts.sum(0).astype(int).tolist(), **cond,
           "any_negative_point": bool(tab["negative_point"].any()), "clipped_to_zero": False,
           "method_note": "solve(M^T, q), negatives kept as is (prereg); no clipping in point or draws"}
    log(f"1b: cond(M) {cond['cond_row_normalised']:.2f}; negative point {res['any_negative_point']}; "
        + "; ".join(f"{r.tactic} {r.corrected:.3f} [{r.ci_both_lo:.3f}; {r.ci_both_hi:.3f}] neg {r.share_negative_both:.3f}"
                    for r in tab.itertuples()))
    return res, tab


# ---------------------------------------------------------------- 1c
def team_check(df, eng, log):
    pos_cfg = load_config(ROOT / "configs" / "possession.yaml")
    teams_tab = tprof.team_table(ROOT / pos_cfg["extraction"]["out_dir"], df["game_id"])
    x = tprof.attach_teams(df[["game_id", "offense_team"]], teams_tab)
    team_of_row = x["team"].to_numpy()
    exp = _load_script("team_profile").EXPECTATIONS
    locked = pd.read_csv(LOCKED / "team_spearman.csv")
    rows = []
    for kind, vals in (("forced", eng.forced), ("soft", eng.soft)):
        s, c = cs.team_game_sums(tprof.TOP8, eng.gidx, team_of_row, vals, eng.G)
        for key, (measure, e) in exp.items():
            if measure not in T:
                continue
            k = T.index(measure)
            obs = (s.sum(0)[:, k] / c.sum(0))
            point = tprof.spearman(e, dict(zip(tprof.TOP8, obs)), tprof.TOP8)
            ref = locked[(locked["expectation"] == key) & (locked["count"] == kind)]["spearman"].iloc[0]
            if not np.isclose(point, ref, atol=1e-12):
                raise RuntimeError(f"{key} {kind}: Spearman {point} != locked {ref}")
            d = cs.team_spearman_boot(e, tprof.TOP8, s, c, k, eng.w)
            v = d[~np.isnan(d)]
            n_exp = len(e)
            rows.append({"expectation": key, "count": kind, "teams_with_expectation": n_exp, "teams_ranked": len(tprof.TOP8),
                         "spearman": point, "ci_lo": float(np.quantile(v, 0.025)), "ci_hi": float(np.quantile(v, 0.975)),
                         "n_valid_draws": int(len(v)), "display": cs.interpret_n(n_exp) or f"{point:.3f}"})
    out = pd.DataFrame(rows)
    log("1c: " + "; ".join(f"{r.expectation} {r.count} n={r.teams_with_expectation} {r.display} "
                            f"[{r.ci_lo:.2f}; {r.ci_hi:.2f}]" for r in out.itertuples()))
    return out


# ---------------------------------------------------------------- 1d
def global_table(df, eng, summary, log):
    counts = np.array(summary["correction"]["confusion_counts"], float)
    forced = eng.forced.mean(0)
    soft = eng.soft.mean(0)
    weak = eng.weak[eng.weak_mask].mean(0)
    tab = cs.global_share_table(forced, soft, weak, counts.sum(1), counts.sum(0))
    cross = cs.weak_by_forced(df["weak_label"].to_numpy(), df["tactic"].to_numpy())
    res = {"n_runs": int(len(df)), "n_weak_4class": int(eng.weak_mask.sum()), "n_human": int(counts.sum())}
    log("1d: " + "; ".join(f"{r.tactic} forced {r.oof_forced:.3f} soft {r.oof_soft:.3f} weak {r.weak_4class:.3f} "
                            f"human {r.human_e_main:.3f} model@E {r.model_on_e_main:.3f}" for r in tab.itertuples()))
    return res, tab, cross


# ---------------------------------------------------------------- 1e
def c1_without_buzzer(df, cfg, log):
    main = _load_script("context_usage_3d2")
    cut = cs.cut_by_period_end(df["game_clock_end"]).to_numpy()
    sub = df[~cut].reset_index(drop=True)
    if sub["game_id"].nunique() != df["game_id"].nunique():
        raise RuntimeError("a game lost every run; bootstrap draws would not match")
    eng = main.Engine(sub, N_DRAWS, SEED_GAMES)
    t_cell = cu.time_left_cell(sub["game_clock_start"])
    xm, rm = (t_cell == "lt2").to_numpy(), (t_cell == "gt6").to_numpy()
    comp = main.comparisons(eng, {"C1": (xm, rm)}, int(cfg["comparisons"]["min_n"]), {"C1": False})
    locked = pd.read_csv(LOCKED / "comparisons.csv")
    locked = locked[locked["comparison"] == "C1"].set_index("tactic")
    rows = []
    for r in comp.itertuples():
        rank = int(locked.loc[r.tactic, "holm_rank"])
        lvl = cs.holm_level(rank, 8)
        # interval at the registered Holm level of the same comparison (for size only, not a test)
        s_x, c_x = cu.per_game_sums(eng.gidx, xm, eng.forced, eng.G)
        s_r, c_r = cu.per_game_sums(eng.gidx, rm, eng.forced, eng.G)
        k = T.index(r.tactic)
        d = cu.boot_shares(s_x, c_x, eng.w)[:, k] - cu.boot_shares(s_r, c_r, eng.w)[:, k]
        lo, hi = cu.pct_ci(d, lvl)
        rows.append({"tactic": r.tactic, "n_x": r.n_x, "n_ref": r.n_ref,
                     "share_x": r.share_x, "share_ref": r.share_ref, "diff_a": r.diff_a,
                     "ci_raw_lo": r.ci_raw_lo, "ci_raw_hi": r.ci_raw_hi, "p": r.p,
                     "registered_holm_rank": rank, "ci_at_registered_level_lo": lo, "ci_at_registered_level_hi": hi,
                     "registered_level": lvl, "diff_b": r.diff_b, "diff_i": r.diff_i, "diff_iii": r.diff_iii,
                     "sign_a": r.sign_a, "sign_b": r.sign_b, "sign_i": r.sign_i, "sign_iii": r.sign_iii,
                     "locked_diff_a": float(locked.loc[r.tactic, "diff_a"])})
    out = pd.DataFrame(rows)
    t_all = cu.time_left_cell(df["game_clock_start"])
    removed = {c: {"n_cell": int((t_all == c).sum()), "removed": int(((t_all == c) & cut).sum())}
               for c in ["gt6", "m2_6", "lt2"]}
    res = {"label": "KHÁM PHÁ, thiết kế sau khi thấy kết quả 3d-2", "rule": "game_clock_end <= 1.0 s (tracking)",
           "removed_total": int(cut.sum()), "n_kept": int(len(sub)), "removed_by_cell": removed}
    log(f"1e: removed {int(cut.sum())} runs (clock end <= 1 s); by cell {removed}; "
        + "; ".join(f"{r.tactic} {r.diff_a * 100:+.2f} [{r.ci_raw_lo * 100:.2f}; {r.ci_raw_hi * 100:.2f}]"
                    for r in out.itertuples()))
    return res, out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    snap = wb.prepare_output_dir(out)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    t0 = time.time()
    log(f"3d-2 supplement (DESCRIPTIVE / EXPLORATORY). commit {snap['commit']} dirty={snap['dirty']}")
    summary = check_locked(log)
    cfg = load_config(ROOT / "configs" / "3d2_prereg.yaml")
    main3d2 = _load_script("context_usage_3d2")
    df = main3d2.load_inputs(cfg, log)
    idx = pd.read_csv(ROOT / cfg["data"]["index"], dtype={"possession_id": str}, encoding="utf-8",
                      usecols=["possession_id", "game_clock_end"])
    df = df.merge(idx, on="possession_id", how="left", validate="one_to_one")
    eng = main3d2.Engine(df, N_DRAWS, SEED_GAMES)

    r1a, sp = feature_loop(df, log)
    r1b, corr_tab = correction(summary, eng, log)
    team = team_check(df, eng, log)
    r1d, glob, cross = global_table(df, eng, summary, log)
    r1e, c1 = c1_without_buzzer(df, cfg, log)

    sp.to_csv(out / "feature_context_spearman.csv", index=False, encoding="utf-8")
    corr_tab.to_csv(out / "correction_ci.csv", index=False, encoding="utf-8")
    team.to_csv(out / "team_spearman_ci.csv", index=False, encoding="utf-8")
    glob.to_csv(out / "global_shares.csv", index=False, encoding="utf-8")
    cross.to_csv(out / "weak_by_forced.csv", encoding="utf-8")
    c1.to_csv(out / "c1_no_buzzer.csv", index=False, encoding="utf-8")
    res = {"commit": snap["commit"], "dirty": snap["dirty"], "label": "3d-2 bổ sung: mô tả / khám phá",
           "draws": N_DRAWS, "seed_games": SEED_GAMES, "seed_confusion": SEED_M,
           "feature_loop": r1a, "correction": r1b, "global": r1d, "c1_no_buzzer": r1e,
           "seconds": round(time.time() - t0, 1)}
    with open(out / "supplement.json", "w", encoding="utf-8") as f:
        json.dump(main3d2.clean(res), f, ensure_ascii=False, indent=2, default=str)
    (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "output_sha256.txt", "w", encoding="utf-8") as f:
        for p in sorted(out.iterdir()):
            if p.name != "output_sha256.txt":
                f.write(f"{sha256(p)} *{p.name}\n")
    print(f"done in {time.time() - t0:.1f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
