"""
3d-0 (2c) diagnostics, POST-HOC and exploratory: written after the first join run (join_run1) failed the gate,
to explain why. Changes no rule, threshold or gate value. Reads the join output, the PBP files and, for the
stage3_input question only, the possession ids and "unclear" membership of the raw sheet / team files.

    python scripts/diag_pbp_3d0.py --join outputs/3d0/join_run1 --out outputs/3d0/diag_run1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.data import pbp as P  # noqa: E402
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402

PBP_DIR = ROOT / "data/external/pbp/sealneaward_5c9ee6e"
STAGE3 = ROOT / "data/annotations/raw/stage3_input"
RAW_SHEET = ROOT / "data/annotations/raw/labeling_sheet_clean_v2-1.csv"


def q(s: pd.Series, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    return {str(k): round(float(v), 2) for k, v in s.quantile(list(qs)).items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--join", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    snap = prepare_output_dir(ROOT / args.out)
    out = ROOT / args.out
    j = pd.read_csv(ROOT / args.join / "runs_joined.csv", dtype={"game_id": str}, low_memory=False)
    pg = pd.read_csv(ROOT / args.join / "per_game.csv", dtype={"game_id": str}).set_index("game_id")
    u = j[j.drop_reason.isna()].copy()
    res: dict = {"git": snap, "join": args.join}

    # 1. clock difference to the nearest FG / turnover / foul whose EVENTNUM is in the run's event_ids
    rows = []
    for g, d in u.groupby("game_id"):
        df = P.load_game(PBP_DIR / f"{g}.csv")[0]
        c = df[df.EVENTMSGTYPE.isin([1, 2, 5, 6])]
        for x in d.itertuples():
            ids = {int(i) for i in str(x.event_ids).split(";")}
            cc = c[c.EVENTNUM.isin(ids) & (c.PERIOD == x.quarter)]
            diff = np.nan
            if len(cc):
                dd = cc.clock - x.game_clock_end
                diff = float(dd.loc[dd.abs().idxmin()])
            rows.append({"game_id": g, "possession_id": x.possession_id, "match": x.match, "nearest_in_ids_diff": diff})
    near = pd.DataFrame(rows)
    near.to_csv(out / "nearest_event_diff.csv", index=False, encoding="utf-8")
    per_game = near.groupby("game_id").nearest_in_ids_diff.agg(
        median="median", iqr=lambda s: float(s.quantile(0.75) - s.quantile(0.25)),
        within1_of_median=lambda s: float(((s - s.median()).abs() <= 1).mean()), n_no_candidate=lambda s: int(s.isna().sum()))
    per_game["ending_share"] = pg.usable_match_ending / pg.usable
    per_game = per_game.sort_values("median")
    per_game.to_csv(out / "clock_offset_per_game.csv", encoding="utf-8")
    res["nearest_in_ids_diff_all_usable"] = q(near.nearest_in_ids_diff.dropna())
    res["nearest_in_ids_none_share"] = float(near.nearest_in_ids_diff.isna().mean())
    res["games_median_offset_gt_3s"] = int((per_game["median"].abs() > 3).sum())
    res["games_iqr_gt_5s"] = int((per_game["iqr"] > 5).sum())
    res["corr_median_offset_vs_ending_share"] = float(np.corrcoef(per_game["median"], per_game.ending_share)[0, 1])
    res["ending_clock_diff"] = q(u.loc[u.match == "ending", "end_clock_diff"])

    # 2. c4 offense team breakdown
    k = u[u.chance_side.isin(["home", "visitor"]) & u.pipeline_side.notna()].copy()
    k["mis"] = k.pipeline_side != k.chance_side
    res["c4_by_match"] = k.groupby("match").mis.agg(["size", "sum", "mean"]).round(4).to_dict("index")
    bins = pd.cut(k.control_confidence, [0.6, 0.7, 0.8, 0.9, 1.0])
    res["c4_by_control_confidence"] = {str(b): v for b, v in k.groupby(bins, observed=True).mis.agg(["size", "mean"]).round(4).to_dict("index").items()}
    res["c4_games_over_2pct"] = int((pg.c4_share > 0.02).sum())

    # 3. c3 proxy errors by run outcome (only runs with an ending event have an outcome)
    pf = u.pbp_fga.astype(bool)
    res["c3_fp_by_outcome"] = u[u.proxy_shot & ~pf].outcome.fillna("no_ending_event").value_counts().to_dict()
    res["c3_fn_by_outcome"] = u[~u.proxy_shot & pf].outcome.fillna("no_ending_event").value_counts().to_dict()
    me = u[u.match == "ending"]
    mf = me.pbp_fga.astype(bool)
    tp, fp, fn = int((me.proxy_shot & mf).sum()), int((me.proxy_shot & ~mf).sum()), int((~me.proxy_shot & mf).sum())
    res["c3_on_ending_matched_only"] = {"tp": tp, "fp": fp, "fn": fn, "precision": tp / (tp + fp), "recall": tp / (tp + fn)}

    # 4. 0021500494_0172: pipeline run with that id, and pipeline runs over the Stage 1 window of the same id
    sheet = pd.read_csv(RAW_SHEET, dtype=str, keep_default_na=False)
    s1 = sheet[sheet.possession_id == "0021500494_0172"].iloc[0]
    q3, t0, dur = int(s1.quarter), float(s1.game_clock_start), float(s1.duration_sec)
    # clock runs down: a run [start, end] overlaps the window [t0 - dur, t0] when start > t0 - dur and end < t0
    over = j[(j.game_id == "0021500494") & (j.quarter == q3) & (j.game_clock_start > t0 - dur) & (j.game_clock_end < t0)]
    cols = ["possession_id", "game_clock_start", "game_clock_end", "drop_reason", "match", "chance_side", "pipeline_side", "start_type"]
    res["id_0172"] = {
        "pipeline_run_with_same_id": j.loc[j.possession_id == "0021500494_0172", cols].to_dict("records"),
        "stage1_window": {"quarter": q3, "clock_start": t0, "duration_s": dur},
        "pipeline_runs_covering_stage1_window": over[cols].to_dict("records"),
    }
    un = pd.read_csv(STAGE3 / "unclear_possessions.csv", dtype=str, keep_default_na=False)
    tl = pd.read_csv(STAGE3 / "train_labeled.csv", dtype=str, keep_default_na=False)
    unclear = sheet[sheet.final_label.str.strip().str.lower() == "unclear"].copy()
    unclear["data_row"] = unclear.index + 1
    unclear["in_unclear_file"] = unclear.possession_id.isin(un.possession_id)
    res["stage3_input_drop"] = {
        "raw_rows": len(sheet), "train_labeled": len(tl), "unclear_file": len(un),
        "raw_unclear": len(unclear), "raw_unclear_rows_half_A_1_150": int((unclear.data_row <= 150).sum()),
        "raw_unclear_rows_half_B_151_300": int((unclear.data_row > 150).sum()),
        "unclear_file_rows_from_half_A": int(unclear.loc[unclear.in_unclear_file, "data_row"].le(150).sum()),
        "missing": unclear.loc[~unclear.in_unclear_file, ["possession_id", "data_row"]].to_dict("records"),
    }

    (out / "diag_summary.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
