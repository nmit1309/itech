"""
3d-0, FOURTH AND LAST JOIN (prereg v1.5, amendment 4: join_v4; D39). EXPLORATORY. There is no fifth join.

Starts from the LOCKED join_run2 output (sha256 checked). Runs that join_run2 matched (match == ending) are copied
unchanged. Only ambiguous_match runs (rule i, earliest closing event) and unmatched runs (rule ii, window re-centred
on the game x period clock offset, no widening) are re-joined. Then run points / start type / derived fields are
recomputed for each game, and the gates of join_v4.gates are computed: G1, G2, G3, selection check (analysis_3d1),
G4a, G4b. Reads no hand label, no PPP; tactic_oof is read only for the selection check, as preregistered.

    python scripts/join_pbp_3d0_v4.py --out outputs/3d0/run4

Refuses a dirty tree, an existing / non-ignored out dir, a prereg other than v1.5, and any hash mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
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
from smartcoach.data import pbp_join4 as J4  # noqa: E402
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402
from join_pbp_3d0 import check_hashes  # noqa: E402
from crossfit_3d1 import selection_check  # noqa: E402

RUN2 = ROOT / "outputs/3d0/join_run2"
RUN2_SHA = ROOT / "reports/3d0/2c_v2/output_sha256.txt"
OOF = ROOT / "outputs/3d/tactic_oof.parquet"
OOF_SHA = ROOT / "reports/3d1/output_sha256.txt"
ENDING_FIELDS = ["end_eventnum", "end_type", "end_clock_diff", "chance", "outcome", "offense_pbp", "chance_side",
                 "pbp_possession", "chance_start_type", "chance_outcome", "and_one", "score_margin_start",
                 "defense_team_fouls", "defense_in_bonus"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sha(path: Path, sha_file: Path) -> str:
    want = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    got = sha256(path)
    if want.get(path.name) != got:
        raise SystemExit(f"STOP: sha256 of {path} = {got} != {sha_file}")
    return got


def unchanged_rows(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Row-wise equality of two aligned frames: both missing counts as equal, else equal as strings."""
    ok = np.ones(len(a), dtype=bool)
    for col in a.columns:
        x, y = a[col].astype(object), b[col].astype(object)
        both_na = x.isna().values & y.isna().values
        ok &= both_na | (x.astype(str).values == y.astype(str).values)
    return ok


def share(n, d):
    return float(n / d) if d else None


def rejoin_game(j, df, info, ch, cfg, shift_gp, shift_g):
    """Apply join_v4 to the non-ending runs of one game; recompute points / start type for the whole game."""
    jv = cfg["join_v2"]
    window, types = tuple(jv["clock_window_s"]), jv["candidate_types"]
    ch_by_num = ch.set_index("chance")
    end_ev = {int(k): int(v) for k, v in ch_by_num.end_eventnum.dropna().items()}
    j = j.copy()
    j["match_run2"] = j["match"]
    j["join4_rule"] = None
    j["join4_window_lo"] = np.nan
    j["join4_window_hi"] = np.nan
    j["join4_n_chances"] = np.nan
    j["fga_or_shooting"] = np.nan
    for col in ["join4_rule", "fga_or_shooting", "outcome", "offense_pbp", "chance_side", "chance_start_type",
                "chance_outcome", "and_one", "defense_in_bonus"]:   # flags / strings: object (values unchanged)
        j[col] = j[col].astype(object)
    g = j.game_id.iloc[0]
    for i, run in j[j.match != "ending"].iterrows():
        r = SimpleRun(run)
        s = shift_gp.get((g, r.quarter), shift_g[g])
        res = J4.join4_run(df, r, run.match, window, types, end_ev, s)
        if run.match == "ambiguous_match" and (res["n_candidates"] != run.n_candidates
                                               or res["n_chances"] != run.n_candidate_chances):
            raise SystemExit(f"STOP: candidates of {run.possession_id} differ from join_run2")
        j.loc[i, ["join4_window_lo", "join4_window_hi"]] = res["window"]
        j.loc[i, "join4_n_chances"] = res["n_chances"]
        if res["match"] != "ending":
            continue
        ev, c = res["event"], ch_by_num.loc[res["chance"]]
        j.loc[i, "match"] = "ending"
        j.loc[i, "join4_rule"] = res["rule"]
        j.loc[i, ["end_eventnum", "end_type", "end_clock_diff"]] = [int(ev.EVENTNUM), int(ev.EVENTMSGTYPE),
                                                                    float(ev.clock - run.game_clock_end)]
        j.loc[i, ["outcome", "chance", "chance_side", "pbp_possession", "chance_start_type", "chance_outcome"]] = [
            P.run_outcome(ev), res["chance"], c.side, int(c.pbp_possession), c.start_type, c.outcome]
        j.loc[i, "and_one"] = bool(c.and_one)
        j.loc[i, "offense_pbp"] = res["offense"]
        j.loc[i, "fga_or_shooting"] = bool(J4.is_fga_or_shooting(ev))
        off = res["offense"]
        if off in ("home", "visitor"):
            margin = c.score_margin_start
            j.loc[i, "score_margin_start"] = margin if off == c.side else (-margin if c.side in ("home", "visitor") else np.nan)
            if not pd.isna(run.game_clock_start):
                fouls, pn = P.team_fouls_before(df, r.quarter, P.other(off), float(run.game_clock_start))
                limit = 4 if r.quarter <= 4 else 3
                j.loc[i, ["defense_team_fouls", "defense_in_bonus"]] = [fouls, bool(fouls >= limit or pn)]
    j["efficiency_eligible"] = j.drop_reason.isna() & (j.match == "ending") & j.offense_pbp.isin(["home", "visitor"])
    # run points (join_v2.run_points) and start type, whole game, same code as join_run2
    j["points"] = 0
    j["first_run_of_chance"] = False
    j = j.sort_values("frame_start").reset_index(drop=True)
    has = j.match == "ending"
    for cnum, grp in j[has].groupby("chance"):
        j.loc[grp.index[-1], "points"] = int(ch_by_num.loc[cnum, "points"])
        j.loc[grp.index[0], "first_run_of_chance"] = True
    j["start_type"] = np.where(~has, None, np.where(j.first_run_of_chance, j.chance_start_type, "within_chance_dead_ball"))
    return j


class SimpleRun:
    """Attribute view of one run row with the fields join_v4 reads."""

    def __init__(self, row):
        self.quarter = int(row.quarter)
        self.game_clock_end = float(row.game_clock_end)
        self.game_clock_start = float(row.game_clock_start)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg", default="configs/3d_prereg.yaml")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / args.prereg).read_text(encoding="utf-8"))
    assert cfg["version"] == 1.5, "fourth join needs prereg v1.5 (amendment 4)"
    j4 = cfg["join_v4"]
    out = ROOT / args.out
    snap = prepare_output_dir(out)
    print("git:", snap)

    sha_runs = check_sha(RUN2 / "runs_joined.csv", RUN2_SHA)
    check_sha(RUN2 / "chances.csv", RUN2_SHA)
    check_sha(OOF, OOF_SHA)
    manifest = pd.read_csv(ROOT / cfg["data"]["manifest"], dtype=str)
    games = {Path(f).stem for f in manifest.json_file}
    assert len(games) == 60
    pbp_dir = ROOT / cfg["data"]["pbp_dir"]
    check_hashes(pbp_dir, games)

    run2 = pd.read_csv(RUN2 / "runs_joined.csv", dtype={"game_id": str})
    ch2 = pd.read_csv(RUN2 / "chances.csv", dtype={"game_id": str})
    u2 = run2[run2.drop_reason.isna()]
    shift_gp, shift_g = J4.period_shift(u2, J4.CENTRE_V2)

    all_runs, team_rows = [], []
    for g in sorted(games):
        df, info = P.load_game(pbp_dir / f"{g}.csv")
        b = P.ChanceBuilder(df, info).build()
        df["chance"] = b.chance_of_row
        ch = b.table()
        c2 = ch2[ch2.game_id == g]
        if len(c2) != len(ch) or not np.array_equal(c2.end_eventnum.fillna(-1).values, ch.end_eventnum.fillna(-1).values):
            raise SystemExit(f"STOP: chance table of {g} differs from join_run2")
        j = rejoin_game(run2[run2.game_id == g].drop(columns=["pbp_fga", "proxy_shot", "g3_mismatch"]),
                        df, info, ch, cfg, shift_gp, shift_g)
        all_runs.append(j)
        for side in ("home", "visitor"):
            derived = int(ch.loc[ch.side == side, "points"].sum()) + b.nonposs[side]
            team_rows.append({"game_id": g, "side": side, "final_score": info[f"final_{side}"], "derived_points": derived,
                              "diff": derived - info[f"final_{side}"]})
        print(f"{g}: usable ending {int((j.drop_reason.isna() & (j.match == 'ending')).sum())}")

    runs = pd.concat(all_runs, ignore_index=True)
    team = pd.DataFrame(team_rows)

    # run-2 ending rows must be unchanged in every ending field
    a = run2[run2.match == "ending"].set_index("possession_id")[ENDING_FIELDS]
    b_ = runs.set_index("possession_id").loc[a.index, ENDING_FIELDS]
    same = unchanged_rows(a, b_)
    if not same.all():
        raise SystemExit(f"STOP: {int((~same).sum())} run-2 ending rows changed")

    u = runs[runs.drop_reason.isna()].copy()
    n_usable = len(u)
    assert n_usable == 12089
    ending = u.match == "ending"
    known = ending & u.offense_pbp.isin(["home", "visitor"]) & u.pipeline_side.notna()
    u["g3_mismatch"] = np.where(known, u.pipeline_side != u.offense_pbp, np.nan)
    new = ending & (u.match_run2 != "ending")
    u["proxy_shot"] = u.shot_target_direction.notna()

    # gates
    g1 = share(int(ending.sum()), n_usable)
    exact = team.assign(ok=team["diff"] == 0).groupby("game_id").ok.all()
    g2 = int(exact.sum())
    g3 = share(int(np.nansum(u.g3_mismatch)), int(known.sum()))
    sel = selection_check(pd.read_parquet(OOF), runs, cfg["analysis_3d1"]["selection_check"]["material_gap_pp"], out, print)
    g4a_d = u[new & u.proxy_shot]
    g4a = share(int(g4a_d.fga_or_shooting.astype(bool).sum()), len(g4a_d))
    g4b_d = u[new & u.v1_ending_chance.notna()]
    g4b = share(int((g4b_d.chance == g4b_d.v1_ending_chance).sum()), len(g4b_d))
    gc, g4c = cfg["gate"], j4["gates"]
    gate = {
        "g1_matched_ending": {"value": g1, "n": int(ending.sum()), "of": n_usable, "threshold": gc["g1_matched_ending_min"],
                              "pass": g1 >= gc["g1_matched_ending_min"]},
        "g2_games_exact": {"value": g2, "of": 60, "threshold": gc["g2_games_exact_min"], "pass": g2 >= gc["g2_games_exact_min"]},
        "g3_offense_mismatch": {"value": g3, "n": int(np.nansum(u.g3_mismatch)), "of": int(known.sum()),
                                "threshold": gc["g3_offense_mismatch_max"], "pass": g3 <= gc["g3_offense_mismatch_max"]},
        "selection_check": {"gap_pp_kept_minus_dropped": sel["gap_pp_kept_minus_dropped"], "threshold_pp": sel["threshold_pp"],
                            "n_kept": sel["n_kept"], "n_dropped": sel["n_dropped"], "pass": not sel["stop_section3"]},
        "g4a_new_shot_runs_fga_or_shooting": {"value": g4a, "n": int(g4a_d.fga_or_shooting.astype(bool).sum()),
                                              "of": len(g4a_d), "threshold": g4c["g4a_min"],
                                              "pass": g4a is not None and g4a >= g4c["g4a_min"]},
        "g4b_new_runs_eventid_agreement": {"value": g4b, "n": int((g4b_d.chance == g4b_d.v1_ending_chance).sum()),
                                           "of": len(g4b_d), "threshold": g4c["g4b_min"],
                                           "pass": g4b is not None and g4b >= g4c["g4b_min"]},
    }
    gate["all_pass"] = all(v["pass"] for v in gate.values())

    # descriptive (no gate)
    pg = u.groupby("game_id").agg(usable=("possession_id", "size"), ending=("match", lambda s: int((s == "ending").sum())),
                                  ambiguous_match=("match", lambda s: int((s == "ambiguous_match").sum())),
                                  unmatched=("match", lambda s: int((s == "unmatched").sum())),
                                  efficiency_eligible=("efficiency_eligible", "sum"),
                                  new=("join4_rule", lambda s: int(s.notna().sum())),
                                  g3_n=("g3_mismatch", lambda s: int(s.notna().sum())),
                                  g3_mismatch=("g3_mismatch", lambda s: int(np.nansum(s)))).reset_index()
    pg["excluded_share"] = 1 - pg.efficiency_eligible / pg.usable
    pg["ending_share"] = pg.ending / pg.usable
    pg["g2_exact"] = pg.game_id.map(exact)
    nk = u[new & known]
    summary = {
        "git": snap, "prereg": args.prereg, "prereg_version": cfg["version"], "exploratory": True,
        "join": "fourth and last (join_v4); no fifth join", "run2_runs_joined_sha256": sha_runs,
        "runs": len(runs), "usable": n_usable,
        "match_counts_usable": u.match.value_counts().to_dict(),
        "match_counts_all": runs.match.value_counts().to_dict(),
        "new_ending_usable_by_rule": u.loc[new, "join4_rule"].value_counts().to_dict(),
        "new_ending_usable_by_run2_match": u.loc[new, "match_run2"].value_counts().to_dict(),
        "run2_ending_rows_unchanged": int(same.sum()),
        "efficiency_eligible": int(u.efficiency_eligible.sum()),
        "offense_unknown_usable": int((ending & ~u.offense_pbp.isin(["home", "visitor"])).sum()),
        "offense_unknown_new": int((new & ~u.offense_pbp.isin(["home", "visitor"])).sum()),
        "g3_new_runs_only": {"n": int(np.nansum(nk.g3_mismatch)), "of": len(nk), "value": share(int(np.nansum(nk.g3_mismatch)), len(nk))},
        "new_outcome": u.loc[new, "outcome"].value_counts().to_dict(),
        "new_end_clock_diff_q": {str(k): round(float(v), 2) for k, v in
                                 u.loc[new, "end_clock_diff"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).items()},
        "excluded_share_q": {str(k): round(float(v), 4) for k, v in pg.excluded_share.quantile([0, .25, .5, .75, 1]).items()},
        "games_excluded_over_30pct": pg.loc[pg.excluded_share > 0.30, "game_id"].tolist(),
        "ending_share_games_ge_90pct": int((pg.ending_share >= 0.90).sum()),
        "c1_team_rows_exact": int((team["diff"] == 0).sum()),
        "gate": gate, "seconds": round(time.perf_counter() - t0, 1),
    }
    runs = runs.merge(u[["possession_id", "proxy_shot", "g3_mismatch"]], on="possession_id", how="left")
    runs.to_csv(out / "runs_joined_v4.csv", index=False, encoding="utf-8")
    u[new | (u.match_run2 != "ending")][["game_id", "possession_id", "quarter", "game_clock_end", "match_run2", "match",
                                         "join4_rule", "join4_window_lo", "join4_window_hi", "join4_n_chances", "chance",
                                         "end_eventnum", "end_type", "end_clock_diff", "outcome", "offense_pbp",
                                         "pipeline_side", "proxy_shot", "fga_or_shooting", "v1_ending_chance",
                                         "g3_mismatch"]].to_csv(out / "rejoined_runs.csv", index=False, encoding="utf-8")
    team.to_csv(out / "team_points.csv", index=False, encoding="utf-8")
    pg.to_csv(out / "per_game.csv", index=False, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    with open(out / "output_sha256.txt", "w", encoding="utf-8") as f:
        for p in sorted(out.glob("*")):
            if p.name != "output_sha256.txt":
                f.write(f"{sha256(p)} *{p.name}\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
