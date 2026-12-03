"""
3d-0 (2c), SECOND JOIN (prereg v1.2, amendment 2: join_v2 / checks_v2). EXPLORATORY: the method was chosen after
join_run1 failed the gate and after its clock-offset / eventId diagnostics were seen. Gate thresholds unchanged.

Join by period + PBP clock within the window of run.game_clock_end + ending-event type; EVENTNUM is not a key.
Several chances among the candidates -> ambiguous_match (no pick). Offense team from the PBP actor of the ending
event. Reads no hand label. Every run of the 60 games is processed the same way.

    python scripts/join_pbp_3d0_v2.py --out outputs/3d0/<run>

Refuses a dirty tree or an out dir that is not gitignored. Stops if any PBP hash differs.
Writes: chances.csv, runs_joined.csv, team_points.csv, period_points.csv, per_game.csv, excluded_per_game.csv,
eventid_agreement.csv, offense_mismatch_runs.csv, chain_violations.csv, summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.data import pbp as P  # noqa: E402
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402
from join_pbp_3d0 import chain_check, check_hashes  # noqa: E402

OFFSETS = ROOT / "reports/3d0/2c/clock_offset_per_game.csv"


def e_games() -> tuple[set[str], dict]:
    """Set E of join_v2.window_choice and the window it gives (recomputed, must equal the prereg window)."""
    c = pd.read_csv(OFFSETS, dtype={"game_id": str})
    e = c[(c["median"].abs() <= 3) & (c["iqr"] <= 5)]
    centre, spread = float(e["median"].median()), float(e["iqr"].median())
    lo, hi = centre - 1.5 * spread, centre + 1.5 * spread
    return set(e.game_id), {"n_E": len(e), "centre": centre, "spread": spread, "raw": [lo, hi],
                            "rounded_outward": [float(np.floor(lo * 10) / 10), float(np.ceil(hi * 10) / 10)]}


def join_game(runs, df, info, chances, cfg):
    jv = cfg["join_v2"]
    window, types = tuple(jv["clock_window_s"]), jv["candidate_types"]
    v1_window, v1_types = tuple(cfg["join"]["ending_event"]["clock_window_s"]), cfg["join"]["ending_event"]["priority"]
    side_of_team = {info["home_id"]: "home", info["visitor_id"]: "visitor"}
    ch_by_num = chances.set_index("chance")
    chance_of_eventnum = dict(zip(df.EVENTNUM, df["chance"]))
    out = []
    for run in runs.itertuples():
        m = P.find_ending_v2(df, run, window, types)
        rec = {"possession_id": run.possession_id, "match": m["match"], "n_candidates": m["n_candidates"],
               "n_candidate_chances": m["n_chances"], "end_eventnum": np.nan, "end_type": np.nan,
               "end_clock_diff": np.nan, "chance": np.nan, "outcome": None, "offense_pbp": m["offense"]}
        if m["match"] == "ending":
            ev = m["event"]
            ch = ch_by_num.loc[m["chance"]]
            rec.update(end_eventnum=int(ev.EVENTNUM), end_type=int(ev.EVENTMSGTYPE),
                       end_clock_diff=float(ev.clock - run.game_clock_end), outcome=P.run_outcome(ev),
                       chance=m["chance"], chance_side=ch.side, pbp_possession=int(ch.pbp_possession),
                       chance_start_type=ch.start_type, chance_outcome=ch.outcome, and_one=bool(ch.and_one))
            off = m["offense"]
            if off in ("home", "visitor"):
                margin = ch.score_margin_start
                rec["score_margin_start"] = margin if off == ch.side else (-margin if ch.side in ("home", "visitor") else np.nan)
                if not pd.isna(run.game_clock_start):
                    fouls, pn = P.team_fouls_before(df, int(run.quarter), P.other(off), float(run.game_clock_start))
                    limit = 4 if run.quarter <= 4 else 3
                    rec.update(defense_team_fouls=fouls, defense_in_bonus=bool(fouls >= limit or pn))
        # v1.1 eventId join (join_run1 rule), only for the eventid_agreement check
        ev1 = P.find_ending_event(df, run, v1_window, v1_types)
        c1 = chance_of_eventnum.get(ev1.EVENTNUM, -1) if ev1 is not None else -1
        rec["v1_ending_chance"] = int(c1) if c1 >= 0 and c1 in ch_by_num.index else np.nan
        if not pd.isna(run.game_clock_start):
            rec["time_left_period_s"] = float(run.game_clock_start)
            rec["time_left_game_s"] = float(run.game_clock_start) + (720 * (4 - run.quarter) if run.quarter <= 4 else 0)
        rec["pipeline_side"] = side_of_team.get(run.offense_team) if not pd.isna(run.offense_team) else None
        out.append(rec)
    j = runs.merge(pd.DataFrame(out), on="possession_id", how="left")
    j["efficiency_eligible"] = j.drop_reason.isna() & (j.match == "ending") & j.offense_pbp.isin(["home", "visitor"])

    # run points (join_v2.run_points) and start type
    j["points"] = 0
    j["first_run_of_chance"] = False
    j = j.sort_values("frame_start").reset_index(drop=True)
    has = j.match == "ending"
    for c, g in j[has].groupby("chance"):
        j.loc[g.index[-1], "points"] = int(ch_by_num.loc[c, "points"])
        j.loc[g.index[0], "first_run_of_chance"] = True
    j["start_type"] = np.where(~has, None, np.where(j.first_run_of_chance, j.chance_start_type, "within_chance_dead_ball"))
    return j


def share(n, d):
    return float(n / d) if d else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg", default="configs/3d_prereg.yaml")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / args.prereg).read_text(encoding="utf-8"))
    assert cfg["version"] == 1.2, "second join needs prereg v1.2 (amendment 2)"
    out = ROOT / args.out
    snap = prepare_output_dir(out)
    print("git:", snap)

    E, window_calc = e_games()
    if window_calc["rounded_outward"] != list(cfg["join_v2"]["clock_window_s"]):
        raise SystemExit(f"STOP: window recomputed from {OFFSETS.name} = {window_calc} != prereg")
    manifest = pd.read_csv(ROOT / cfg["data"]["manifest"], dtype=str)
    games = {Path(f).stem for f in manifest.json_file}
    assert len(games) == 60
    pbp_dir = ROOT / cfg["data"]["pbp_dir"]
    check_hashes(pbp_dir, games)
    index = pd.read_csv(ROOT / cfg["data"]["index"], dtype={"game_id": str})
    assert set(index.game_id) == games

    win = cfg["join_v2"]["clock_window_s"]
    all_ch, all_runs, team_rows, period_rows, game_rows = [], [], [], [], []
    pbp_cache = {}
    for g in sorted(games):
        df, info = P.load_game(pbp_dir / f"{g}.csv")
        b = P.ChanceBuilder(df, info).build()
        df["chance"] = b.chance_of_row
        pbp_cache[g] = df
        ch = b.table()
        all_ch.append(ch)
        j = join_game(index[index.game_id == g], df, info, ch, cfg)
        all_runs.append(j)
        for side in ("home", "visitor"):
            derived = int(ch.loc[ch.side == side, "points"].sum()) + b.nonposs[side]
            final = info[f"final_{side}"]
            team_rows.append({
                "game_id": g, "side": side, "team_id": info[f"{side}_id"], "abbr": info[f"{side}_abbr"],
                "final_score": final, "derived_points": derived, "diff": derived - final,
                "technical_ft_points": b.nonposs[side], "misattributed_points": b.misattributed[side],
                "unattributed_points": b.unattributed[side],
                "usable_run_points": int(j.loc[(j.chance_side == side) & j.drop_reason.isna(), "points"].sum()),
                "all_run_points": int(j.loc[j.chance_side == side, "points"].sum()),
            })
            for p, sc in info["period_scores"].items():
                dp = int(ch.loc[(ch.side == side) & (ch.period <= p), "points"].sum())
                tech = df[(df.ft_kind == "tech") & (df.side == side) & (df.PERIOD <= p)].points.sum()
                period_rows.append({"game_id": g, "side": side, "period": p, "pbp_score": sc[side],
                                    "derived_cum": int(dp + tech), "diff": int(dp + tech - sc[side])})
        print(f"{g}: usable {int(j.drop_reason.isna().sum())}, "
              f"ending {int((j.drop_reason.isna() & (j.match == 'ending')).sum())}")

    chances = pd.concat(all_ch, ignore_index=True)
    runs = pd.concat(all_runs, ignore_index=True)
    runs["in_E"] = runs.game_id.isin(E)
    team, period = pd.DataFrame(team_rows), pd.DataFrame(period_rows)
    u = runs[runs.drop_reason.isna()].copy()
    n_usable = len(u)
    ending = u.match == "ending"
    known = ending & u.offense_pbp.isin(["home", "visitor"]) & u.pipeline_side.notna()
    u["g3_mismatch"] = np.where(known, u.pipeline_side != u.offense_pbp, np.nan)

    # c3 shot proxy v2 (no event_ids)
    fga = []
    for r in u.itertuples():
        df = pbp_cache[r.game_id]
        e = df[(df.PERIOD == r.quarter) & df.EVENTMSGTYPE.isin([1, 2])
               & (df.clock >= r.game_clock_end + win[0]) & (df.clock <= r.game_clock_start + win[1])]
        fga.append(len(e) > 0)
    u["pbp_fga"] = fga
    u["proxy_shot"] = u.shot_target_direction.notna()

    def conf(d):
        tp = int((d.proxy_shot & d.pbp_fga).sum()); fp = int((d.proxy_shot & ~d.pbp_fga).sum())
        fn = int((~d.proxy_shot & d.pbp_fga).sum()); tn = int((~d.proxy_shot & ~d.pbp_fga).sum())
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": share(tp, tp + fp), "recall": share(tp, tp + fn)}

    # per game: match classes, exclusion, G3
    pg = u.groupby("game_id").agg(
        usable=("possession_id", "size"), ending=("match", lambda s: int((s == "ending").sum())),
        ambiguous_match=("match", lambda s: int((s == "ambiguous_match").sum())),
        unmatched=("match", lambda s: int((s == "unmatched").sum())),
        efficiency_eligible=("efficiency_eligible", "sum"),
        g3_n=("g3_mismatch", lambda s: int(s.notna().sum())), g3_mismatch=("g3_mismatch", lambda s: int(np.nansum(s))),
    ).reset_index()
    pg["offense_unknown"] = pg.ending - pg.efficiency_eligible
    pg["excluded"] = pg.usable - pg.efficiency_eligible
    pg["excluded_share"] = pg.excluded / pg.usable
    pg["ending_share"] = pg.ending / pg.usable
    pg["g3_share"] = pg.g3_mismatch / pg.g3_n
    pg["in_E"] = pg.game_id.isin(E)
    exact = team.assign(ok=team["diff"] == 0).groupby("game_id").ok.all()
    pg["g2_exact"] = pg.game_id.map(exact)
    excl = pg[["game_id", "in_E", "usable", "unmatched", "ambiguous_match", "offense_unknown", "excluded",
               "excluded_share"]].sort_values("excluded_share", ascending=False)

    # PBP internal: actor offense vs chance team
    oc = u[ending & u.offense_pbp.isin(["home", "visitor"]) & u.chance_side.isin(["home", "visitor"])]
    actor_vs_chance = {"n": len(oc), "disagree": int((oc.offense_pbp != oc.chance_side).sum())}

    # eventid agreement (E games)
    ue = u[u.in_E]
    v1e = ue.v1_ending_chance.notna()
    both = v1e & (ue.match == "ending")
    cls = np.select([~v1e, both & (ue.chance == ue.v1_ending_chance), both, ue.match == "ambiguous_match"],
                    ["no_v1_ending", "same_chance", "other_chance", "ambiguous_match"], "unmatched")
    agree_tab = pd.crosstab(ue.game_id, cls).reset_index()
    agreement = {"E_games": len(E), "E_usable": len(ue), "v1_ending": int(v1e.sum()),
                 "v2_ending": int((ue.match == "ending").sum()), "both": int(both.sum()),
                 "same_chance_of_both": share(int((both & (ue.chance == ue.v1_ending_chance)).sum()), int(both.sum())),
                 "v1_ending_classed_by_v2": pd.Series(cls[v1e.values]).value_counts().to_dict()}

    chain = chain_check(runs.assign(chance_side=runs.chance_side.where(runs.match == "ending"),
                                    pbp_possession=runs.pbp_possession.where(runs.match == "ending")))

    g1 = share(int(ending.sum()), n_usable)
    g2 = int(exact.sum())
    g3 = share(int(np.nansum(u.g3_mismatch)), int(known.sum()))
    gc = cfg["gate"]
    gate = {
        "g1_matched_ending": {"value": g1, "n": int(ending.sum()), "of": n_usable,
                              "threshold": gc["g1_matched_ending_min"], "pass": g1 >= gc["g1_matched_ending_min"]},
        "g2_games_exact": {"value": g2, "of": 60, "threshold": gc["g2_games_exact_min"], "pass": g2 >= gc["g2_games_exact_min"]},
        "g3_offense_mismatch": {"value": g3, "n": int(np.nansum(u.g3_mismatch)), "of": int(known.sum()),
                                "threshold": gc["g3_offense_mismatch_max"], "pass": g3 <= gc["g3_offense_mismatch_max"]},
    }
    gate["all_pass"] = all(v["pass"] for v in gate.values())

    runs = runs.merge(u[["possession_id", "pbp_fga", "proxy_shot", "g3_mismatch"]], on="possession_id", how="left")
    mis_runs = u[u.g3_mismatch == 1][["game_id", "possession_id", "quarter", "game_clock_start", "game_clock_end",
                                      "pipeline_side", "offense_pbp", "chance_side", "end_type", "outcome",
                                      "control_confidence"]]
    for name, d in [("chances", chances), ("runs_joined", runs), ("team_points", team), ("period_points", period),
                    ("per_game", pg), ("excluded_per_game", excl), ("eventid_agreement", agree_tab),
                    ("offense_mismatch_runs", mis_runs), ("chain_violations", chain)]:
        d.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")

    def by_conf(d):
        bins = pd.cut(d.control_confidence, [0.6, 0.7, 0.8, 0.9, 1.0])
        return {str(k): v for k, v in d.groupby(bins, observed=True).g3_mismatch.agg(["size", "mean"]).round(4).to_dict("index").items()}

    kn = u[known]
    summary = {
        "git": snap, "prereg": args.prereg, "prereg_version": cfg["version"], "exploratory": True,
        "window": win, "window_recomputed": window_calc,
        "games": 60, "runs": len(runs), "usable": n_usable, "chances": len(chances),
        "match_counts_usable": u.match.value_counts().to_dict(), "match_counts_all": runs.match.value_counts().to_dict(),
        "efficiency_eligible": int(u.efficiency_eligible.sum()),
        "offense_unknown_usable": int((ending & ~u.offense_pbp.isin(["home", "visitor"])).sum()),
        "ending_type_usable": u.loc[ending, "end_type"].astype(int).value_counts().to_dict(),
        "outcome_usable": u.loc[ending, "outcome"].value_counts().to_dict(),
        "end_clock_diff_quantiles": {str(k): round(float(v), 2) for k, v in
                                     u.loc[ending, "end_clock_diff"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()},
        "ending_share_E": share(int((ending & u.in_E).sum()), int(u.in_E.sum())),
        "ending_share_notE": share(int((ending & ~u.in_E).sum()), int((~u.in_E).sum())),
        "c1_team_rows_exact": int((team["diff"] == 0).sum()), "c1_games_exact": g2,
        "c1_misattributed_total": int(team.misattributed_points.sum()),
        "c1_coverage_usable_points": int(team.usable_run_points.sum()), "c1_coverage_all_run_points": int(team.all_run_points.sum()),
        "c1_final_points_total": int(team.final_score.sum()),
        "c2_period_rows": len(period), "c2_period_rows_exact": int((period["diff"] == 0).sum()),
        "c3_all_usable": conf(u), "c3_ending_only": conf(u[ending]),
        "g3_by_control_confidence": by_conf(kn), "g3_E": share(int(np.nansum(kn[kn.in_E].g3_mismatch)), int(kn.in_E.sum())),
        "g3_notE": share(int(np.nansum(kn[~kn.in_E].g3_mismatch)), int((~kn.in_E).sum())),
        "g3_by_end_type": {str(int(k)): v for k, v in kn.groupby("end_type").g3_mismatch.agg(["size", "mean"]).round(4).to_dict("index").items()},
        "g3_games_over_2pct": int((pg.g3_share > 0.02).sum()),
        "g3_per_game_quantiles": {str(k): round(float(v), 4) for k, v in pg.g3_share.quantile([0, 0.5, 1]).items()},
        "actor_vs_chance_team": actor_vs_chance, "eventid_agreement": agreement,
        "excluded_share_quantiles": {str(k): round(float(v), 4) for k, v in pg.excluded_share.quantile([0, 0.25, 0.5, 0.75, 1]).items()},
        "excluded_share_E_vs_notE": {"E": share(int(pg[pg.in_E].excluded.sum()), int(pg[pg.in_E].usable.sum())),
                                     "notE": share(int(pg[~pg.in_E].excluded.sum()), int(pg[~pg.in_E].usable.sum()))},
        "c5": {"pairs": chain.attrs["n_pairs"], "time_violations": int(chain.time_violation.sum()),
               "team_violations": int(chain.team_violation.sum())},
        "gate": gate, "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
