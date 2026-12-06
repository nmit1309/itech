"""
Derived numbers for the numbers registry: values printed in the frozen documents that are simple functions of
locked outputs but are not stored in any output file (shares of a crosstab, n pairs stored as tuples, weak-label
shares by group). Each value lists its formula and inputs. Reads no hand label and calls no model.

Inputs: committed tables under reports/, plus (for the 3d-1 weak shares and the index counts) the locked
gitignored inputs outputs/3d/tactic_oof.parquet (sha256 checked), outputs/3d0/join_run2/runs_joined.csv (sha256
checked), outputs/3d0/run4/runs_joined_v4.csv (sha256 checked) and data/real/events_v1/possessions_index.csv.

Usage (from smartcoach-model/, a few seconds):
  python scripts/derive_numbers.py            # writes reports/derived_numbers.json
  python scripts/derive_numbers.py --check    # recomputes and compares with the committed file (exit 1 on change)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "derived_numbers.json"
T4 = ["pick_and_roll", "isolation", "motion_offense", "fast_break"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected(listing: Path, name: str) -> str:
    for line in listing.read_text(encoding="utf-8").splitlines():
        if line.strip().endswith("*" + name):
            return line.split()[0]
    raise KeyError(name)


def item(value, formula, inputs):
    return {"value": float(value), "formula": formula, "inputs": inputs}


def derive() -> dict:
    out = {}
    # 3d-2 supplement 1d: weak label x forced tactic crosstab
    src = "reports/3d2/supplement/weak_by_forced.csv"
    x = pd.read_csv(ROOT / src, index_col=0)
    out["d3d2_forced_pnr_total"] = item(x["pick_and_roll"].sum(), "sum of column pick_and_roll", [src])
    out["d3d2_weak_ambiguous_total"] = item(x.loc["ambiguous"].sum(), "sum of row ambiguous", [src])
    out["d3d2_pnr_weak_ambiguous_pct"] = item(100 * x.loc["ambiguous", "pick_and_roll"] / x["pick_and_roll"].sum(),
                                              "100 * [ambiguous, pick_and_roll] / column sum", [src])
    for t in T4:
        out[f"d3d2_ambiguous_forced_{t}_pct"] = item(100 * x.loc["ambiguous", t] / x.loc["ambiguous"].sum(),
                                                     f"100 * [ambiguous, {t}] / row sum", [src])
    # v1.0.1 (1d denominators): weak share is over the runs with a 4-class rule label, OOF share over all runs;
    # the OOF share on exactly the rule-labeled runs is the like-for-like comparison
    weak4 = x.drop(index="ambiguous")
    out["d3d2_weak4_total"] = item(weak4.to_numpy().sum(), "sum of the crosstab without row ambiguous", [src])
    out["d3d2_forced_total"] = item(x.to_numpy().sum(), "sum of the whole crosstab (all runs)", [src])
    out["d3d2_oof_pnr_on_weak4_n"] = item(weak4["pick_and_roll"].sum(),
                                          "column pick_and_roll without row ambiguous", [src])
    out["d3d2_oof_pnr_on_weak4_pct"] = item(100 * weak4["pick_and_roll"].sum() / weak4.to_numpy().sum(),
                                            "100 * pick_and_roll forced / runs with a 4-class rule label", [src])
    out["d3d2_weak_pnr_n"] = item(weak4.loc["pick_and_roll"].sum(), "row pick_and_roll", [src])
    # M4 precision for pick_and_roll on E-main (locked 3.5b metrics, 3 seeds; no hand label read here)
    msrc = "reports/3.5b/metrics/metrics.csv"
    met = pd.read_csv(ROOT / msrc)
    m4 = met[(met["model"] == "M4_xgboost_all21") & (met["subset"] == "E-main") & (met["scheme"] == "4class")
             & (met["group"] == "registered")]
    if len(m4) != 3:
        raise SystemExit(f"expected 3 M4 E-main rows in {msrc}, got {len(m4)}")
    out["m4_emain_precision_pnr_mean"] = item(m4["precision_pick_and_roll"].mean(),
                                              "mean over seeds 42/43/44 of precision_pick_and_roll, M4, E-main, 4class",
                                              [msrc])
    out["m4_emain_precision_pnr_pct"] = item(100 * m4["precision_pick_and_roll"].mean(),
                                             "100 * m4_emain_precision_pnr_mean", [msrc])
    out["m4_emain_pred_pnr_n_s42"] = item(
        round(m4.iloc[0]["recall_pick_and_roll"] * m4.iloc[0]["support_pick_and_roll"]
              / m4.iloc[0]["precision_pick_and_roll"]),
        "predicted pick_and_roll on E-main, seed 42 = recall * support / precision", [msrc])

    # Stage 4 (R5, dashboard): all21 - noncircular7 on the weak test, mean of 3 seeds each (3.5c points table;
    # same weak-test reads as 3.5b B0, no new read)
    psrc = "reports/3.5c/run1/1c_points.csv"
    pts = pd.read_csv(ROOT / psrc)
    wt = {}
    for mname in ("M4_xgboost_all21", "M5_xgboost_noncircular7"):
        s = pts[pts["model"] == mname]
        if len(s) != 3:
            raise SystemExit(f"expected 3 seeds of {mname} in {psrc}, got {len(s)}")
        wt[mname] = s["weak_test_macro_f1"].mean()
    out["weak_test_gap_m4_minus_m5_mean3"] = item(
        wt["M4_xgboost_all21"] - wt["M5_xgboost_noncircular7"],
        "mean over seeds of weak_test_macro_f1, M4_xgboost_all21 minus M5_xgboost_noncircular7", [psrc])

    # 3d-2 comparisons: n pairs stored as tuples
    src = "reports/3d2/comparisons.csv"
    c = pd.read_csv(ROOT / src)
    for cid in ("C1", "C2"):
        r = c[c["comparison"] == cid].iloc[0]
        for col in ("n_i", "n_iii"):
            a, b = ast.literal_eval(r[col])
            out[f"d3d2_{cid}_{col}_x"] = item(a, f"{col}[0] of {cid}", [src])
            out[f"d3d2_{cid}_{col}_ref"] = item(b, f"{col}[1] of {cid}", [src])

    # 3d-1: weak-label shares, kept vs dropped (same grouping as crossfit_3d1.selection_check)
    oof_p = ROOT / "outputs" / "3d" / "tactic_oof.parquet"
    jr_p = ROOT / "outputs" / "3d0" / "join_run2" / "runs_joined.csv"
    if sha256(oof_p) != expected(ROOT / "reports" / "3d1" / "output_sha256.txt", "tactic_oof.parquet"):
        raise SystemExit("tactic_oof sha256 mismatch")
    if sha256(jr_p) != expected(ROOT / "reports" / "3d0" / "2c_v2" / "output_sha256.txt", "runs_joined.csv"):
        raise SystemExit("runs_joined.csv sha256 mismatch")
    oof = pd.read_parquet(oof_p, columns=["possession_id", "weak_label"])
    jr = pd.read_csv(jr_p, dtype={"possession_id": str}, usecols=["possession_id", "drop_reason", "efficiency_eligible"])
    m = jr[jr["drop_reason"].isna()].merge(oof, on="possession_id", how="left", validate="1:1")
    m["group"] = m["efficiency_eligible"].astype(bool).map({True: "kept", False: "dropped"})
    ins = ["outputs/3d/tactic_oof.parquet", "outputs/3d0/join_run2/runs_joined.csv"]
    for g in ("kept", "dropped"):
        s = m[m["group"] == g]
        for lab in T4 + ["ambiguous"]:
            out[f"d3d1_weak_{lab}_{g}_pct"] = item(100 * (s["weak_label"] == lab).mean(),
                                                   f"100 * share of weak_label == {lab} in group {g}", ins)

    # 3d-0 join 4 (run4): same weak-label shares, kept vs dropped (same grouping as join_pbp_3d0_v4 / selection_check)
    j4_p = ROOT / "outputs" / "3d0" / "run4" / "runs_joined_v4.csv"
    if sha256(j4_p) != expected(ROOT / "reports" / "3d0" / "run4" / "output_sha256.txt", "runs_joined_v4.csv"):
        raise SystemExit("runs_joined_v4.csv sha256 mismatch")
    j4 = pd.read_csv(j4_p, dtype={"possession_id": str}, usecols=["possession_id", "drop_reason", "efficiency_eligible"])
    m4j = j4[j4["drop_reason"].isna()].merge(oof, on="possession_id", how="left", validate="1:1")
    m4j["group"] = m4j["efficiency_eligible"].astype(bool).map({True: "kept", False: "dropped"})
    ins4 = ["outputs/3d/tactic_oof.parquet", "outputs/3d0/run4/runs_joined_v4.csv"]
    for g in ("kept", "dropped"):
        s = m4j[m4j["group"] == g]
        out[f"d3d0j4_n_{g}"] = item(len(s), f"count of usable runs in group {g}", ins4)
        for lab in T4 + ["ambiguous"]:
            out[f"d3d0j4_weak_{lab}_{g}_pct"] = item(100 * (s["weak_label"] == lab).mean(),
                                                     f"100 * share of weak_label == {lab} in group {g}", ins4)

    # index: drop reasons
    idx_rel = "data/real/events_v1/possessions_index.csv"
    idx = pd.read_csv(ROOT / idx_rel, usecols=["drop_reason"])
    for k, v in idx["drop_reason"].fillna("usable").value_counts().items():
        out[f"index_drop_{k}"] = item(v, f"count of drop_reason == {k}", [idx_rel])
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    new = derive()
    if args.check:
        old = json.loads(OUT.read_text(encoding="utf-8"))
        bad = [k for k in set(old) | set(new)
               if k not in old or k not in new or abs(old[k]["value"] - new[k]["value"]) > 1e-9]
        print(f"derived numbers: {len(new)} recomputed, {len(bad)} differ {sorted(bad)}")
        return 1 if bad else 0
    OUT.write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(new)} values)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
