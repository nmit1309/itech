"""
3d, THIRD JOIN (prereg v1.4, join_v3): tie-break of join_run2 ambiguous_match runs by the distance from each candidate
event's PLAYER1 to the ball at the run-end frame. EXPLORATORY (D14). Reads no hand label, not the blind pack.

    python scripts/join_pbp_3d0_v3.py calibrate --out outputs/3d0/<dir>    # E games, correctly joined ending runs only
    python scripts/join_pbp_3d0_v3.py validate  --out outputs/3d0/<dir>    # E games, ambiguous runs with an eventId answer
    python scripts/join_pbp_3d0_v3.py apply --validation outputs/3d0/<dir>/validation.json --out outputs/3d0/<dir>

Every step refuses a dirty tree or a non-gitignored out dir, checks the PBP hashes and the sha256 of join_run2's
runs_joined.csv. validate / apply read d_max / margin from the prereg (values_from_calibration) only.
apply refuses to run unless the validation file passed, came from a clean commit and used the same parameters.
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
from smartcoach.data import pbp_tiebreak as TB  # noqa: E402
from smartcoach.data.sportvu import parse_game  # noqa: E402
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402
from join_pbp_3d0 import check_hashes  # noqa: E402
from join_pbp_3d0_v2 import e_games  # noqa: E402

JOIN2 = ROOT / "outputs/3d0/join_run2"
JOIN2_SHA = ROOT / "reports/3d0/2c_v2/output_sha256.txt"
OOF = ROOT / "outputs/3d/tactic_oof.parquet"
OOF_SHA = ROOT / "reports/3d1/output_sha256.txt"
CLOCK_TOL = 0.05


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha(listing: Path, name: str) -> str:
    for line in listing.read_text(encoding="utf-8").splitlines():
        h, f = line.split(maxsplit=1)
        if f.lstrip("*") == name:
            return h
    raise SystemExit(f"STOP: {name} not in {listing}")


def load_join2() -> pd.DataFrame:
    p = JOIN2 / "runs_joined.csv"
    if sha256(p) != expected_sha(JOIN2_SHA, "runs_joined.csv"):
        raise SystemExit(f"STOP: sha256 of {p} differs from {JOIN2_SHA}")
    return pd.read_csv(p, dtype={"game_id": str, "possession_id": str})


def load_pbp(cfg, g):
    df, info = P.load_game(ROOT / cfg["data"]["pbp_dir"] / f"{g}.csv")
    b = P.ChanceBuilder(df, info).build()
    df["chance"] = b.chance_of_row
    return df, info, b


def end_frame(frames, run) -> int:
    """Run-end frame (frame_end is exclusive); its tracking clock must equal game_clock_end."""
    i = int(run.frame_end) - 1
    gc = frames.game_clock[i]
    if not ((np.isnan(gc) and pd.isna(run.game_clock_end)) or abs(gc - run.game_clock_end) <= CLOCK_TOL):
        raise SystemExit(f"STOP: {run.possession_id} tracking clock {gc} != game_clock_end {run.game_clock_end}")
    return i


def dists_at(frames, i):
    return TB.frame_distances(frames.player_ids[i], frames.player_xy[i], frames.ball[i])


def run_tiebreak(df, run, frames, cfg, d_max, margin):
    """join_v3.rule on one ambiguous run; checks that the candidate set equals join_run2's."""
    window, types = tuple(cfg["join_v2"]["clock_window_s"]), cfg["join_v2"]["candidate_types"]
    n_all, cand = TB.candidates_v2(df, run, window, types)
    if n_all != run.n_candidates or cand.chance.nunique() != run.n_candidate_chances:
        raise SystemExit(f"STOP: {run.possession_id} candidate set differs from join_run2")
    d = dists_at(frames, end_frame(frames, run))
    cand = cand.assign(dist=[TB.actor_distance(e, d) for e in cand.itertuples()])
    return TB.tiebreak_v3(cand, d_max, margin), len(cand)


def params(cfg):
    v = cfg["join_v3"]["parameters"]["values_from_calibration"]
    if v["d_max_ft"] is None or v["margin_ft"] is None:
        raise SystemExit("STOP: calibration values are not in the prereg yet")
    return float(v["d_max_ft"]), float(v["margin_ft"])


# ---------------------------------------------------------------- steps

def calibrate(cfg, runs, E, out, log):
    u = runs[runs.drop_reason.isna() & runs.game_id.isin(E) & (runs.match == "ending")
             & (runs.v1_ending_chance == runs.chance)]
    rows = []
    for g in sorted(E):
        df, _, _ = load_pbp(cfg, g)
        frames = parse_game(ROOT / "data/real/raw" / f"{g}.json")
        ev_by_num = df.set_index("EVENTNUM")
        for r in u[u.game_id == g].itertuples():
            d = dists_at(frames, end_frame(frames, r))
            ev = ev_by_num.loc[int(r.end_eventnum)]
            rows.append({"game_id": g, "possession_id": r.possession_id, "end_type": int(r.end_type),
                         "actor_distance": TB.actor_distance(ev, d), "top_gap": TB.top_gap(d), "n_players": len(d)})
        del frames
        log(f"{g}: {int((u.game_id == g).sum())} runs")
    t = pd.DataFrame(rows)
    t.to_csv(out / "calibration_runs.csv", index=False, encoding="utf-8")
    ok = t[t.actor_distance.notna()]
    cal = TB.calibrate(ok.actor_distance.to_numpy(), ok.top_gap.to_numpy())
    q = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    res = {"n_correctly_joined": len(t), "n_with_distance": len(ok), "n_without_distance": int(t.actor_distance.isna().sum()),
           "missing_by_end_type": t[t.actor_distance.isna()].end_type.value_counts().to_dict(),
           "actor_distance_quantiles": {str(k): round(float(v), 3) for k, v in ok.actor_distance.quantile(q).items()},
           "top_gap_quantiles": {str(k): round(float(v), 3) for k, v in ok.top_gap.quantile(q).items()}, **cal}
    return res


def validate(cfg, runs, E, out, log):
    d_max, margin = params(cfg)
    u = runs[runs.drop_reason.isna() & runs.game_id.isin(E) & (runs.match == "ambiguous_match")
             & runs.v1_ending_chance.notna()]
    rows = []
    for g in sorted(E):
        sub = u[u.game_id == g]
        if sub.empty:
            continue
        df, _, _ = load_pbp(cfg, g)
        frames = parse_game(ROOT / "data/real/raw" / f"{g}.json")
        for r in sub.itertuples():
            res, n = run_tiebreak(df, r, frames, cfg, d_max, margin)
            rows.append({"game_id": g, "possession_id": r.possession_id, "n_candidates_in_chance": n,
                         "n_candidate_chances": int(r.n_candidate_chances), "resolved": res["resolved"],
                         "reason": res["reason"], "d1": res["d1"], "d2": res["d2"], "chance_v3": res["chance"],
                         "offense_v3": res["offense"], "answer": int(r.v1_ending_chance)})
        del frames
        log(f"{g}: {len(sub)} ambiguous runs with an eventId answer")
    t = pd.DataFrame(rows)
    t.to_csv(out / "validation_runs.csv", index=False, encoding="utf-8")
    s = TB.accuracy_table(t)
    s["by_n_candidate_chances"] = {str(k): {"n": len(x), "resolved": int(x.resolved.sum()),
                                            "correct": int((x.resolved & (x.chance_v3 == x.answer)).sum())}
                                   for k, x in t.groupby("n_candidate_chances")}
    fail = TB.condition(s, cfg["join_v3"]["validation"].get("min_n", 100), 0.90)
    s.update(d_max_ft=d_max, margin_ft=margin, apply_condition_pass=fail is None, fail_reason=fail)
    return s


def apply(cfg, runs, E, out, log, validation_path):
    d_max, margin = params(cfg)
    v = json.loads((ROOT / validation_path).read_text(encoding="utf-8"))
    vs = v["validation"]
    if not vs["apply_condition_pass"] or v["git"]["dirty"] or (vs["d_max_ft"], vs["margin_ft"]) != (d_max, margin):
        raise SystemExit(f"STOP: validation {validation_path} did not pass / dirty / other parameters")
    games = sorted(runs.game_id.unique())
    assert len(games) == 60
    all_runs, team_rows, details = [], [], []
    for g in games:
        df, info, b = load_pbp(cfg, g)
        ch = b.table()
        ch_by_num = ch.set_index("chance")
        j = runs[runs.game_id == g].copy()
        # sanity: the recomputation reproduces join_run2 points and start_type before any tie-break
        chk = TB.recompute_points(j.copy(), ch_by_num).set_index("possession_id").loc[j.possession_id]
        if not ((chk.points.to_numpy() == j.points.to_numpy()).all()
                and (chk.start_type.fillna("") .to_numpy() == j.start_type.fillna("").to_numpy()).all()):
            raise SystemExit(f"STOP: {g} recomputed points / start_type differ from join_run2")
        amb = j[j.match == "ambiguous_match"]
        upd = {}
        if len(amb):
            frames = parse_game(ROOT / "data/real/raw" / f"{g}.json")
            for r in amb.itertuples():
                res, n = run_tiebreak(df, r, frames, cfg, d_max, margin)
                details.append({"game_id": g, "possession_id": r.possession_id, "usable": pd.isna(r.drop_reason),
                                "resolved": res["resolved"], "reason": res["reason"], "d1": res["d1"], "d2": res["d2"],
                                "chance_v3": res["chance"], "offense_v3": res["offense"]})
                if res["resolved"]:
                    upd[r.possession_id] = TB.resolved_fields(r, res, df, ch_by_num)
            del frames
        j = TB.apply_resolutions(j, upd)
        j = TB.recompute_points(j, ch_by_num)
        j["efficiency_eligible"] = j.drop_reason.isna() & (j.match == "ending") & j.offense_pbp.isin(["home", "visitor"])
        all_runs.append(j)
        for side in ("home", "visitor"):
            derived = int(ch.loc[ch.side == side, "points"].sum()) + b.nonposs[side]
            team_rows.append({"game_id": g, "side": side, "final_score": info[f"final_{side}"],
                              "derived_points": derived, "diff": derived - info[f"final_{side}"],
                              "usable_run_points": int(j.loc[(j.chance_side == side) & j.drop_reason.isna(), "points"].sum())})
        log(f"{g}: ambiguous {len(amb)}, resolved {len(upd)}")
    new = pd.concat(all_runs, ignore_index=True)
    new["in_E"] = new.game_id.isin(E)
    team = pd.DataFrame(team_rows)
    det = pd.DataFrame(details)
    u = new[new.drop_reason.isna()].copy()
    n_usable = len(u)
    assert n_usable == 12089
    ending = u.match == "ending"
    known = ending & u.offense_pbp.isin(["home", "visitor"]) & u.pipeline_side.notna()
    mism = int((u[known].pipeline_side != u[known].offense_pbp).sum())
    exact = team.assign(ok=team["diff"] == 0).groupby("game_id").ok.all()
    gc = cfg["gate"]
    g1, g3 = ending.sum() / n_usable, mism / known.sum()
    gate = {"g1_matched_ending": {"value": float(g1), "n": int(ending.sum()), "of": n_usable,
                                  "threshold": gc["g1_matched_ending_min"], "pass": bool(g1 >= gc["g1_matched_ending_min"])},
            "g2_games_exact": {"value": int(exact.sum()), "of": 60, "threshold": gc["g2_games_exact_min"],
                               "pass": bool(exact.sum() >= gc["g2_games_exact_min"])},
            "g3_offense_mismatch": {"value": float(g3), "n": mism, "of": int(known.sum()),
                                    "threshold": gc["g3_offense_mismatch_max"], "pass": bool(g3 <= gc["g3_offense_mismatch_max"])}}
    gate["all_pass"] = all(x["pass"] for x in gate.values())

    pg = u.groupby("game_id").agg(
        usable=("possession_id", "size"), ending=("match", lambda s: int((s == "ending").sum())),
        tiebreak=("tiebreak", lambda s: int(s.astype(bool).sum())),
        ambiguous_match=("match", lambda s: int((s == "ambiguous_match").sum())),
        unmatched=("match", lambda s: int((s == "unmatched").sum())),
        efficiency_eligible=("efficiency_eligible", "sum")).reset_index()
    pg["offense_unknown"] = pg.ending - pg.efficiency_eligible
    pg["excluded"] = pg.usable - pg.efficiency_eligible
    pg["excluded_share"] = pg.excluded / pg.usable
    pg["in_E"] = pg.game_id.isin(E)
    pg = pg.sort_values("excluded_share", ascending=False)

    # selection check (analysis_3d1.selection_check, unchanged threshold / stop rule)
    if sha256(OOF) != expected_sha(OOF_SHA, "tactic_oof.parquet"):
        raise SystemExit("STOP: tactic_oof.parquet sha256 differs")
    from crossfit_3d1 import selection_check
    sel = selection_check(pd.read_parquet(OOF), new, cfg["analysis_3d1"]["selection_check"]["material_gap_pp"], out, log)

    ud = det[det.usable] if len(det) else det
    res = {"gate": gate, "match_counts_usable": u.match.value_counts().to_dict(),
           "match_counts_all": new.match.value_counts().to_dict(),
           "efficiency_eligible": int(u.efficiency_eligible.sum()),
           "offense_unknown_usable": int((ending & ~u.offense_pbp.isin(["home", "visitor"])).sum()),
           "ambiguous_v2_usable": len(ud), "resolved_usable": int(ud.resolved.sum()),
           "unresolved_by_reason_usable": ud[~ud.resolved].reason.value_counts().to_dict(),
           "resolved_all": int(det.resolved.sum()), "ambiguous_v2_all": len(det),
           "resolved_end_type_usable": u[u.tiebreak.astype(bool)].end_type.astype(int).value_counts().to_dict(),
           "excluded_share_quantiles": {str(k): round(float(v), 4) for k, v in
                                        pg.excluded_share.quantile([0, 0.25, 0.5, 0.75, 1]).items()},
           "games_excluded_over_30pct": pg[pg.excluded_share > 0.30][["game_id", "excluded_share"]].round(4).to_dict("records"),
           "c1_coverage_usable_points": int(team.usable_run_points.sum()),
           "selection": sel, "d_max_ft": d_max, "margin_ft": margin, "validation_file": str(validation_path)}
    new.to_csv(out / "runs_joined_v3.csv", index=False, encoding="utf-8")
    det.to_csv(out / "tiebreak_runs.csv", index=False, encoding="utf-8")
    team.to_csv(out / "team_points.csv", index=False, encoding="utf-8")
    pg.to_csv(out / "excluded_per_game.csv", index=False, encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["calibrate", "validate", "apply"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--validation")
    ap.add_argument("--prereg", default="configs/3d_prereg.yaml")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / args.prereg).read_text(encoding="utf-8"))
    if cfg["version"] != 1.4:
        raise SystemExit("third join needs prereg v1.4")
    out = ROOT / args.out
    snap = prepare_output_dir(out)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(str(s))

    log(f"git: {snap}")
    E, _ = e_games()
    assert len(E) == 34
    manifest = pd.read_csv(ROOT / cfg["data"]["manifest"], dtype=str)
    games = {Path(f).stem for f in manifest.json_file}
    check_hashes(ROOT / cfg["data"]["pbp_dir"], games)
    runs = load_join2()
    assert set(runs.game_id) == games and len(runs) == 15040
    if args.step == "calibrate":
        res = {"calibration": calibrate(cfg, runs, E, out, log)}
    elif args.step == "validate":
        res = {"validation": validate(cfg, runs, E, out, log)}
    else:
        if not args.validation:
            raise SystemExit("apply needs --validation")
        res = {"apply": apply(cfg, runs, E, out, log, args.validation)}
    res.update(git=snap, step=args.step, prereg_version=cfg["version"], exploratory=True,
               seconds=round(time.perf_counter() - t0, 1))
    name = {"calibrate": "calibration.json", "validate": "validation.json", "apply": "summary.json"}[args.step]
    (out / name).write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "output_sha256.txt").write_text(
        "".join(f"{sha256(p)} *{p.name}\n" for p in sorted(out.iterdir()) if p.is_file() and p.name != "output_sha256.txt"),
        encoding="utf-8")
    log(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
