"""
3d-2: tactic usage by game context. DESCRIPTIVE (mô tả), not efficiency. Plan: configs/3d2_prereg.yaml (v1.0,
commit 0f0a8e9, before any usage-by-context number). No points, PPP or outcome; no possession <-> PBP event join.

Usage (venv active, from smartcoach-model/, clean tree, about 1 minute):
  python scripts/context_usage_3d2.py --out outputs/3d/context_run1
Writes the run dir (tables, summary.json, output_sha256.txt) and outputs/3d/context_usage.json (refuses to overwrite).
Reproduction without reading hand labels (scripts/reproduce.sh table_3d2): add --no-hand-labels (skips the correction).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data import pbp as pbpmod
from smartcoach.evaluation import context_usage as cu
from smartcoach.evaluation import team_profile as tprof
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "configs" / "3d2_prereg.yaml"
USAGE_JSON = ROOT / "outputs" / "3d" / "context_usage.json"
T = cu.TACTICS


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha(listing: Path, name: str) -> str:
    for line in listing.read_text(encoding="utf-8").splitlines():
        if line.strip().endswith("*" + name):
            return line.split()[0]
    raise KeyError(name)


def clean(o):
    """JSON-safe: nan -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- inputs
def load_inputs(cfg, log):
    d = cfg["data"]
    oof_path = ROOT / d["tactic_oof"]
    got = sha256(oof_path)
    if got != d["tactic_oof_sha256"]:
        raise RuntimeError(f"tactic_oof sha256 {got} != prereg")
    log(f"tactic_oof sha256 ok ({got[:8]}), reused, not recomputed")
    oof = pd.read_parquet(oof_path)
    idx = pd.read_csv(ROOT / d["index"], dtype={"game_id": str, "possession_id": str}, encoding="utf-8")
    idx = idx[idx["drop_reason"].isna()]
    df = oof.merge(idx[["possession_id", "quarter", "game_clock_start", "shot_clock_start", "offense_team", "T"]],
                   on="possession_id", how="left", validate="one_to_one")
    if len(df) != 12089 or df["quarter"].isna().any():
        raise RuntimeError(f"expected 12089 usable runs with index rows, got {len(df)}")
    p4 = df[[f"p4_{t}" for t in T]].to_numpy()
    if not (np.array(T)[p4.argmax(1)] == df["tactic"].to_numpy()).all():
        raise RuntimeError("tactic != argmax p4")
    return df


def check_pbp_hashes(pbp_dir: Path, games, log):
    ref = pd.read_csv(pbp_dir / "_sha256.csv", encoding="utf-8-sig")
    ref = dict(zip(ref["file"].astype(str), ref["sha256"].str.lower()))
    for g in games:
        f = f"{g}.csv"
        if sha256(pbp_dir / f) != ref.get(f):
            raise RuntimeError(f"PBP hash mismatch {f}")
    log(f"PBP sha256 ok for {len(games)} games")


# ---------------------------------------------------------------- tier B
def tier_b(df, cfg, log):
    d = cfg["data"]
    pbp_dir = ROOT / d["pbp_dir"]
    games = sorted(df["game_id"].unique())
    check_pbp_hashes(pbp_dir, games, log)
    tp_path = ROOT / d["team_points"]
    jr_path = ROOT / d["join_run2"]
    listing = ROOT / "reports" / "3d0" / "2c_v2" / "output_sha256.txt"
    for p in (tp_path, jr_path):
        if sha256(p) != expected_sha(listing, p.name):
            raise RuntimeError(f"{p.name} sha256 mismatch")
    log("join_run2 runs_joined.csv / team_points.csv sha256 ok (used as checks only)")
    team_points = pd.read_csv(tp_path, dtype={"game_id": str}, encoding="utf-8")

    m0 = pd.Series(np.nan, index=df.index)
    mp, mm = m0.copy(), m0.copy()
    b3_rows = []
    for g in games:
        ev, info = pbpmod.load_game(pbp_dir / f"{g}.csv")
        tl = cu.score_timeline(ev)
        sub = df[df["game_id"] == g]
        off = sub["offense_team"].astype(np.int64)
        bad = ~off.isin([info["home_id"], info["visitor_id"]])
        if bad.any():
            raise RuntimeError(f"{g}: offense team not in PBP teams ({int(bad.sum())} runs)")
        home = (off == info["home_id"]).to_numpy()
        q, c = sub["quarter"].astype(int).to_numpy(), sub["game_clock_start"].to_numpy()
        m0.loc[sub.index] = cu.margins(tl, q, c, home, 0.0)
        mp.loc[sub.index] = cu.margins(tl, q, c, home, +2.0)
        mm.loc[sub.index] = cu.margins(tl, q, c, home, -2.0)
        last_p = int(ev["PERIOD"].max())
        v, h = cu.score_at(tl, last_p, 0.0)
        ref = team_points[team_points["game_id"] == g].set_index("team_id")["final_score"]
        ok = int(ref.get(info["home_id"], -1)) == h and int(ref.get(info["visitor_id"], -1)) == v
        b3_rows.append({"game_id": g, "lookup_home": h, "lookup_visitor": v,
                        "ref_home": int(ref.get(info["home_id"], -1)), "ref_visitor": int(ref.get(info["visitor_id"], -1)),
                        "match": ok})
    df["margin"] = m0
    cell0 = df["margin"].map(cu.margin_cell)
    stable = (cell0 == mp.map(cu.margin_cell)) & (cell0 == mm.map(cu.margin_cell))
    b1 = float(stable.mean())

    jr = pd.read_csv(jr_path, dtype={"game_id": str, "possession_id": str}, encoding="utf-8",
                     usecols=["possession_id", "efficiency_eligible", "score_margin_start", "drop_reason"])
    jr = jr[jr["drop_reason"].isna() & (jr["efficiency_eligible"] == True) & jr["score_margin_start"].notna()]  # noqa: E712
    chk = jr.merge(df[["possession_id", "margin"]], on="possession_id", how="inner", validate="one_to_one")
    same = chk["score_margin_start"].map(cu.margin_cell) == chk["margin"].map(cu.margin_cell)
    b2 = float(same.mean())
    b3 = pd.DataFrame(b3_rows)
    g = cfg["tier_b"]["gate"]
    res = {
        "b1": {"value": b1, "n": int(len(df)), "unchanged": int(stable.sum()), "threshold": 0.97, "pass": b1 >= 0.97},
        "b2": {"value": b2, "n": int(len(chk)), "same_cell": int(same.sum()), "threshold": 0.98, "pass": b2 >= 0.98,
               "exact_margin_equal": float((chk["score_margin_start"] == chk["margin"]).mean())},
        "b3": {"games_match": int(b3["match"].sum()), "games": int(len(b3)), "pass": bool(b3["match"].all())},
        "rules": {k: str(v)[:60] for k, v in g.items()},
    }
    res["pass"] = res["b1"]["pass"] and res["b2"]["pass"] and res["b3"]["pass"]
    log(f"tier B gate: B1 {b1:.4f} ({res['b1']['pass']}), B2 {b2:.4f} on {len(chk)} ({res['b2']['pass']}), "
        f"B3 {res['b3']['games_match']}/{res['b3']['games']} ({res['b3']['pass']}) -> {'PASS' if res['pass'] else 'FAIL'}")
    # descriptive: where B2 disagrees, transitions
    trans = pd.crosstab(chk["score_margin_start"].map(cu.margin_cell), chk["margin"].map(cu.margin_cell))
    return res, b3, trans


# ---------------------------------------------------------------- tables
class Engine:
    def __init__(self, df, n_draws, seed):
        self.df = df
        games = sorted(df["game_id"].unique())
        self.gidx = df["game_id"].map({g: i for i, g in enumerate(games)}).to_numpy()
        self.G = len(games)
        self.w = cu.game_weights(self.G, n_draws, seed)
        p4 = df[[f"p4_{t}" for t in T]].to_numpy()
        self.forced = (df["tactic"].to_numpy()[:, None] == np.array(T)[None, :]).astype(float)
        self.soft = p4
        self.conf_mask = (df["confidence"] >= 0.6).to_numpy()
        self.weak = (df["weak_label"].to_numpy()[:, None] == np.array(T)[None, :]).astype(float)
        self.weak_mask = df["weak_label"].isin(T).to_numpy()
        p5 = df[[f"p5_{t}" for t in T + ["ambiguous"]]].to_numpy()
        self.amb5 = (p5.argmax(1) == 4)
        self.amb_weak = (df["weak_label"] == "ambiguous").to_numpy()

    def variant(self, name):
        if name == "a":
            return self.forced, np.ones(len(self.df), bool)
        if name == "b":
            return self.soft, np.ones(len(self.df), bool)
        if name == "i":
            return self.forced, self.conf_mask
        if name == "iii":
            return self.weak, self.weak_mask
        raise KeyError(name)

    def share(self, mask, name, boot=True):
        vals, vm = self.variant(name)
        m = mask & vm
        n = int(m.sum())
        point = vals[m].mean(axis=0) if n else np.full(len(T), np.nan)
        if not boot:
            return n, point, None
        s, c = cu.per_game_sums(self.gidx, m, vals, self.G)
        return n, point, cu.boot_shares(s, c, self.w)


def dimension_table(eng: Engine, dims, min_n):
    rows = []
    for dim, cells in dims.items():
        for cell, mask in cells.items():
            n, pa, da = eng.share(mask, "a")
            _, pb, db = eng.share(mask, "b")
            ni, pi_, _ = eng.share(mask, "i", boot=False)
            nw, pw, _ = eng.share(mask, "iii", boot=False)
            for k, t in enumerate(T):
                enough = n >= min_n
                ci_a = cu.pct_ci(da[:, k]) if enough else (None, None)
                ci_b = cu.pct_ci(db[:, k]) if enough else (None, None)
                rows.append({"dimension": dim, "cell": cell, "tactic": t, "n": n,
                             "games": int(len(np.unique(eng.gidx[mask]))),
                             "enough": enough, "note": "" if enough else "không đủ mẫu",
                             "share_a": pa[k], "ci_a_lo": ci_a[0], "ci_a_hi": ci_a[1],
                             "share_b": pb[k], "ci_b_lo": ci_b[0], "ci_b_hi": ci_b[1],
                             "n_i": ni, "share_i": pi_[k], "n_iii": nw, "share_iii": pw[k],
                             "ambiguous_p5": float(eng.amb5[mask].mean()) if n else np.nan,
                             "ambiguous_weak": float(eng.amb_weak[mask].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def comparisons(eng: Engine, comps, min_n, overlap):
    rows, draws = [], []
    for cid, (xm, rm) in comps.items():
        na, pxa, dxa = eng.share(xm, "a")
        nra, pra, dra = eng.share(rm, "a")
        nxb, pxb, _ = eng.share(xm, "b", boot=False)
        nrb, prb, _ = eng.share(rm, "b", boot=False)
        nxi, pxi, _ = eng.share(xm, "i", boot=False)
        nri, pri, _ = eng.share(rm, "i", boot=False)
        nxw, pxw, _ = eng.share(xm, "iii", boot=False)
        nrw, prw, _ = eng.share(rm, "iii", boot=False)
        tested = na >= min_n and nra >= min_n
        for k, t in enumerate(T):
            d = (dxa[:, k] - dra[:, k]) if tested else None
            est_i = (pxi[k] - pri[k]) if (nxi >= min_n and nri >= min_n) else np.nan
            est_w = (pxw[k] - prw[k]) if (nxw >= min_n and nrw >= min_n) else np.nan
            ci = cu.pct_ci(d) if tested else (None, None)
            rows.append({"comparison": cid, "tactic": t, "n_x": na, "n_ref": nra, "tested": tested,
                         "share_x": pxa[k], "share_ref": pra[k], "diff_a": pxa[k] - pra[k],
                         "ci_raw_lo": ci[0], "ci_raw_hi": ci[1], "p": cu.boot_p(d) if tested else 1.0,
                         "diff_b": pxb[k] - prb[k], "n_i": (nxi, nri), "diff_i": est_i,
                         "n_iii": (nxw, nrw), "diff_iii": est_w, "feature_overlap": bool(overlap[cid])})
            draws.append(d)
    h = cu.holm_ci([r["p"] for r in rows], draws)
    for r, hh in zip(rows, h):
        r.update({"holm_rank": hh["rank"], "holm_level": hh["holm_level"],
                  "holm_ci_lo": hh["holm_ci"][0] if hh["holm_ci"] else None,
                  "holm_ci_hi": hh["holm_ci"][1] if hh["holm_ci"] else None,
                  "holm_excludes_0": hh["holm_excludes_0"]})
        sa, sb, si, sw = (cu.sign(r["diff_a"]), cu.sign(r["diff_b"]), cu.sign(r["diff_i"]), cu.sign(r["diff_iii"]))
        r.update({"sign_a": sa, "sign_b": sb, "sign_i": si, "sign_iii": sw})
        same = sa is not None and sa != 0 and sa == sb == si == sw
        r["distinguishable"] = bool(r["holm_excludes_0"] and same and not r["feature_overlap"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- team and correction
def team_check(df, log):
    pos_cfg = load_config(ROOT / "configs" / "possession.yaml")
    teams = tprof.team_table(ROOT / pos_cfg["extraction"]["out_dir"], df["game_id"])
    x = tprof.attach_teams(df[["game_id", "offense_team", "tactic"] + [f"p4_{t}" for t in T]], teams)
    rows = []
    for team in tprof.TOP8:
        s = x[x["team"] == team]
        r = {"team": team, "games": int(s["game_id"].nunique()), "n": int(len(s))}
        for t in T:
            r[f"forced_{t}"] = float((s["tactic"] == t).mean())
            r[f"soft_{t}"] = float(s[f"p4_{t}"].mean())
        rows.append(r)
    share = pd.DataFrame(rows)
    exp = _load_script("team_profile").EXPECTATIONS
    sp = []
    for key, (measure, e) in exp.items():
        if measure not in T:
            continue
        for kind in ("forced", "soft"):
            obs = dict(zip(share["team"], share[f"{kind}_{measure}"]))
            good, tot = tprof.pair_concordance(e, obs)
            sp.append({"expectation": key, "count": kind, "spearman": tprof.spearman(e, obs, tprof.TOP8),
                       "pairs_as_expected": good, "pairs": tot, "teams_with_expectation": len(e)})
    log("team check: " + "; ".join(f"{r['expectation']} {r['count']} {r['spearman']:.3f} ({r['pairs_as_expected']}/{r['pairs']})"
                                   for r in sp))
    return share, pd.DataFrame(sp)


def correction(df, log):
    priv = pd.read_parquet(ROOT / "outputs" / "3.5b" / "private" / "joined_predictions_labels.parquet",
                           columns=["pipe_id", "stage1_id", "final_label", "in_E-main"])
    blind = set(pd.read_csv(ROOT / "data" / "annotations" / "blind_key" / "blind_key_v1.csv", dtype=str,
                            usecols=["possession_id"])["possession_id"])
    e = priv[priv["in_E-main"] & ~priv["stage1_id"].isin(blind)]
    n_blind = int((priv["in_E-main"] & priv["stage1_id"].isin(blind)).sum())
    probs = []
    for s in (42, 43, 44):
        p = pd.read_parquet(ROOT / "outputs" / "3.5b" / "preds" / f"M4_xgboost_all21_s{s}.parquet")
        probs.append(p.set_index("pipe_id")[[f"prob_{t}" for t in T]])
    mean = sum(probs) / 3
    mean = mean.loc[e["pipe_id"]]
    pred = np.array(T)[mean.to_numpy().argmax(1)]
    if not e["final_label"].isin(T).all():
        raise RuntimeError("E-main label outside the 4 tactics")
    conf = cu.confusion_forced(e["final_label"].to_numpy(), pred)
    q = np.array([(df["tactic"] == t).mean() for t in T])
    corr = cu.invert_correction(conf, q)
    log(f"correction: E-main {int(priv['in_E-main'].sum())}, blind-pack overlap removed {n_blind}, n = {len(e)}")
    return {"n_E_main": int(priv["in_E-main"].sum()), "n_blind_removed": n_blind, "n": int(len(e)),
            "rows_true_cols_pred": T, "confusion_counts": conf.astype(int).tolist(),
            "observed_forced_share": dict(zip(T, q.tolist())), "corrected_share": dict(zip(T, corr.tolist())),
            "corrected_sum": float(corr.sum()), "exploratory": True,
            "limits": "E-main sampled evenly by suggested label; 3.5b M4 checkpoints, not the OOF models"}


# ---------------------------------------------------------------- main
def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-hand-labels", action="store_true",
                    help="reproduction only: skip the exploratory correction (the one step that reads hand labels); "
                         "every other table is unchanged")
    ap.add_argument("--usage-json", default=str(USAGE_JSON),
                    help="dashboard copy of context_usage.json (reproduce.sh: inside --out, never the locked file)")
    args = ap.parse_args()
    out = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    usage_json = Path(args.usage_json) if Path(args.usage_json).is_absolute() else ROOT / args.usage_json
    if usage_json.exists():
        raise FileExistsError(f"{usage_json} exists")
    snap = wb.prepare_output_dir(out)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    t0 = time.time()
    cfg = load_config(PREREG)
    log(f"3d-2 context usage, DESCRIPTIVE. commit {snap['commit']} dirty={snap['dirty']}; prereg v{cfg['version']}")
    df = load_inputs(cfg, log)
    min_n = int(cfg["comparisons"]["min_n"])

    # tier A
    q = df["quarter"].astype(int)
    df["c_quarter"] = cu.quarter_cell(q)
    df["c_time"] = cu.time_left_cell(df["game_clock_start"])
    df["c_half"] = cu.half_cell(q)
    sc_missing = float(df["shot_clock_start"].isna().mean())
    use_sc = sc_missing <= 0.05
    log(f"shot clock missing {sc_missing:.4%} -> {'kept' if use_sc else 'DROPPED (> 5%)'}")
    df["c_shot"] = cu.shot_clock_cell(df["shot_clock_start"])

    # tier B
    gate, b3, trans = tier_b(df, cfg, log)
    use_b = gate["pass"]
    df["c_margin"] = df["margin"].map(cu.margin_cell)
    df["c_clutch"] = np.where(cu.clutch(q, df["game_clock_start"], df["margin"]), "clutch", "not_clutch")

    eng = Engine(df, int(2000), int(3201))
    dims = {"all": {"all": np.ones(len(df), bool)},
            "quarter": {c: (df["c_quarter"] == c).to_numpy() for c in ["q1", "q2", "q3", "q4", "ot"]},
            "time_left": {c: (df["c_time"] == c).to_numpy() for c in ["gt6", "m2_6", "lt2"]},
            "half": {c: (df["c_half"] == c).to_numpy() for c in ["first", "second"]}}
    if use_sc:
        dims["shot_clock"] = {c: (df["c_shot"] == c).to_numpy() for c in ["ge20", "lt20"]}
    if use_b:
        dims["margin"] = {c: (df["c_margin"] == c).to_numpy() for c in ["trail_gt5", "within5", "lead_gt5"]}
        dims["clutch"] = {c: (df["c_clutch"] == c).to_numpy() for c in ["clutch", "not_clutch"]}
    tab = dimension_table(eng, dims, min_n)

    comps = {"C1": ((df["c_time"] == "lt2").to_numpy(), (df["c_time"] == "gt6").to_numpy()),
             "C2": (df["c_quarter"].isin(["q4", "ot"]).to_numpy(), (df["c_quarter"] == "q1").to_numpy())}
    if use_b:
        comps["C3"] = ((df["c_clutch"] == "clutch").to_numpy(), (df["c_clutch"] == "not_clutch").to_numpy())
        comps["C4"] = ((df["c_margin"] == "trail_gt5").to_numpy(), (df["c_margin"] == "lead_gt5").to_numpy())
    comp = comparisons(eng, comps, min_n, cfg["feature_overlap"]["flags"])
    log(f"comparisons: m = {len(comp)}, distinguishable = {int(comp['distinguishable'].sum())}")

    team_share, team_sp = team_check(df, log)
    corr = {"skipped": "--no-hand-labels"} if args.no_hand_labels else correction(df, log)

    # context_usage.json: cell -> list of {tactic, share, ci, n, distinguishable}
    dist = {}
    for _, r in comp.iterrows():
        dist[(r["comparison"], r["tactic"])] = bool(r["distinguishable"])
    cell_comp = {("time_left", "lt2"): "C1", ("time_left", "gt6"): "C1", ("quarter", "q1"): "C2",
                 ("quarter", "q4"): "C2", ("quarter", "ot"): "C2", ("clutch", "clutch"): "C3",
                 ("clutch", "not_clutch"): "C3", ("margin", "trail_gt5"): "C4", ("margin", "lead_gt5"): "C4"}
    usage = {"label": "mô tả (descriptive); forced argmax of OOF M4; not efficiency",
             "prereg": "configs/3d2_prereg.yaml v1.0 (0f0a8e9)", "commit": snap["commit"], "cells": {}}
    for _, r in tab.iterrows():
        key = f"{r['dimension']}:{r['cell']}"
        cid = cell_comp.get((r["dimension"], r["cell"]))
        usage["cells"].setdefault(key, []).append({
            "tactic": r["tactic"], "share": r["share_a"],
            "ci": [r["ci_a_lo"], r["ci_a_hi"]] if r["enough"] else None, "n": int(r["n"]),
            "distinguishable": dist.get((cid, r["tactic"])) if cid else None})

    def wcsv(d, name):
        d.to_csv(out / name, index=False, encoding="utf-8")

    wcsv(tab, "usage_by_dimension.csv")
    wcsv(comp, "comparisons.csv")
    wcsv(team_share, "team_share.csv")
    wcsv(team_sp, "team_spearman.csv")
    wcsv(b3, "gate_b3_per_game.csv")
    trans.to_csv(out / "gate_b2_crosstab.csv", encoding="utf-8")
    summary = {"commit": snap["commit"], "dirty": snap["dirty"], "n_runs": int(len(df)),
               "shot_clock_missing": sc_missing, "shot_clock_used": use_sc, "tier_b_gate": gate, "tier_b_used": use_b,
               "family_m": int(len(comp)), "n_distinguishable": int(comp["distinguishable"].sum()),
               "correction": corr, "seconds": round(time.time() - t0, 1)}
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(clean(summary), f, ensure_ascii=False, indent=2, default=str)
    with open(out / "context_usage.json", "w", encoding="utf-8") as f:
        json.dump(clean(usage), f, ensure_ascii=False, indent=2)
    (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(usage_json, "w", encoding="utf-8") as f:
        json.dump(clean(usage), f, ensure_ascii=False, indent=2)
    with open(out / "output_sha256.txt", "w", encoding="utf-8") as f:
        for p in sorted(out.iterdir()):
            if p.name != "output_sha256.txt":
                f.write(f"{sha256(p)} *{p.name}\n")
    print(f"done in {time.time() - t0:.1f} s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
