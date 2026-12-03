"""
3d-0 (2c): join pipeline runs with play-by-play, derive per-possession context, run the checks and the gate of
configs/3d_prereg.yaml. Reads no hand label. Every run of the 60 games is processed the same way.

    python scripts/join_pbp_3d0.py --out outputs/3d0/<run>

Refuses a dirty tree or an out dir that is not gitignored (git state is snapshot before out exists). Stops if any
PBP file hash differs from _sha256.csv, or if the PBP game set is not the 60 manifest games.
Writes to out: chances.csv, runs_joined.csv (all 15040 runs, unmatched kept), team_points.csv, period_points.csv,
per_game.csv, chain_violations.csv, out_of_scope_0021500503.json, summary.json.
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

from smartcoach.data import pbp as P  # noqa: E402
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402

OUT_OF_SCOPE = "0021500503"


def check_hashes(pbp_dir: Path, games: set[str]) -> None:
    table = pd.read_csv(pbp_dir / "_sha256.csv", encoding="utf-8-sig")
    bad = []
    for r in table.itertuples():
        f = pbp_dir / r.file
        if not f.exists() or f.stat().st_size != int(r.bytes) or hashlib.sha256(f.read_bytes()).hexdigest().upper() != r.sha256.upper():
            bad.append(r.file)
    on_disk = {p.stem for p in pbp_dir.glob("*.csv") if not p.name.startswith("_")}
    listed = {Path(f).stem for f in table.file}
    if bad or on_disk != listed or on_disk != games:
        raise SystemExit(f"STOP: PBP hash/file check failed. bad={bad} disk-listed={sorted(on_disk ^ listed)} "
                         f"disk-manifest={sorted(on_disk ^ games)}")
    print(f"PBP hashes: {len(table)}/{len(table)} match, files == 60 manifest games")


def scan_out_of_scope(roots: list[Path], skip: list[Path]) -> dict:
    """Byte search for the game id in every derived table (csv/json/jsonl/txt/yaml/pkl), parquet via pandas."""
    needle = OUT_OF_SCOPE.encode()
    hits, n_files = [], 0
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not f.is_file() or any(f.is_relative_to(s) for s in skip):
                continue
            ext = f.suffix.lower()
            if ext in {".csv", ".json", ".jsonl", ".txt", ".yaml", ".yml", ".pkl", ".md"}:
                n_files += 1
                if needle in f.read_bytes():
                    hits.append(str(f.relative_to(ROOT)))
            elif ext == ".parquet":
                n_files += 1
                df = pd.read_parquet(f)
                if df.astype(str).apply(lambda c: c.str.contains(OUT_OF_SCOPE, regex=False)).any().any():
                    hits.append(str(f.relative_to(ROOT)))
    return {"game_id": OUT_OF_SCOPE, "roots": [str(r.relative_to(ROOT)) for r in roots],
            "skipped": [str(s.relative_to(ROOT)) for s in skip], "files_scanned": n_files, "files_with_id": hits}


def join_game(runs: pd.DataFrame, df: pd.DataFrame, info: dict, chances: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    window = tuple(cfg["join"]["ending_event"]["clock_window_s"])
    types = cfg["join"]["ending_event"]["priority"]
    side_of_team = {info["home_id"]: "home", info["visitor_id"]: "visitor"}
    ch_by_num = chances.set_index("chance")
    chance_of_eventnum = dict(zip(df.EVENTNUM, df["chance"]))
    out = []
    for run in runs.itertuples():
        rec = {"possession_id": run.possession_id, "match": "unmatched", "end_eventnum": np.nan, "end_type": np.nan,
               "end_clock_diff": np.nan, "chance": np.nan, "outcome": None}
        ev = P.find_ending_event(df, run, window, types)
        ch = None
        if ev is not None:
            c = chance_of_eventnum.get(ev.EVENTNUM, -1)
            rec.update(end_eventnum=int(ev.EVENTNUM), end_type=int(ev.EVENTMSGTYPE),
                       end_clock_diff=float(ev.clock - run.game_clock_end), outcome=P.run_outcome(ev))
            if c >= 0 and c in ch_by_num.index:
                ch = ch_by_num.loc[c]
                rec.update(match="ending", chance=int(c))
            else:
                rec["match"] = "ending_no_chance"
        if ch is None and rec["match"] == "unmatched":
            t = P.time_only_chance(chances, run)
            if t is not None:
                ch = t
                rec.update(match="time_only", chance=int(t.chance))
        if ch is not None:
            team_side = ch.side
            rec.update(chance_side=team_side, chance_team_id=ch.team_id, pbp_possession=int(ch.pbp_possession),
                       chance_start_type=ch.start_type, chance_outcome=ch.outcome, and_one=bool(ch.and_one),
                       score_margin_start=ch.score_margin_start)
            if team_side in ("home", "visitor") and not pd.isna(run.game_clock_start):
                opp = P.other(team_side)
                fouls, pn = P.team_fouls_before(df, int(run.quarter), opp, float(run.game_clock_start))
                limit = 4 if run.quarter <= 4 else 3
                rec.update(defense_team_fouls=fouls, defense_in_bonus=bool(fouls >= limit or pn))
        if not pd.isna(run.game_clock_start):
            rec["time_left_period_s"] = float(run.game_clock_start)
            rec["time_left_game_s"] = float(run.game_clock_start) + (720 * (4 - run.quarter) if run.quarter <= 4 else 0)
        rec["pipeline_side"] = side_of_team.get(run.offense_team) if not pd.isna(run.offense_team) else None
        out.append(rec)
    j = runs.merge(pd.DataFrame(out), on="possession_id", how="left")

    # run points (join.run_points, amendment 1) and start type of the run
    j["points"] = 0
    j["points_by_time"] = False
    j["first_run_of_chance"] = False
    j = j.sort_values("frame_start").reset_index(drop=True)
    has = j.chance.notna()
    for c, g in j[has].groupby("chance"):
        ending = g[g.match == "ending"]
        pts = int(ch_by_num.loc[c, "points"])
        target = ending.index[-1] if len(ending) else g.index[-1]
        j.loc[target, "points"] = pts
        j.loc[target, "points_by_time"] = len(ending) == 0
        j.loc[g.index[0], "first_run_of_chance"] = True
    j["start_type"] = np.where(~has, None, np.where(j.first_run_of_chance, j.chance_start_type, "within_chance_dead_ball"))
    return j


def chain_check(j: pd.DataFrame) -> pd.DataFrame:
    """c5 on consecutive usable runs of one game and period, ordered by frame_start."""
    u = j[j.drop_reason.isna()].sort_values(["game_id", "frame_start"])
    rows = []
    for (g, q), d in u.groupby(["game_id", "quarter"]):
        d = d.reset_index(drop=True)
        for a, b in zip(d.iloc[:-1].itertuples(), d.iloc[1:].itertuples()):
            time_bad = b.game_clock_start > a.game_clock_end + 0.05
            team_bad = False
            if not pd.isna(a.pbp_possession) and not pd.isna(b.pbp_possession):
                same_pbp = a.pbp_possession == b.pbp_possession
                pipe_same = a.offense_team == b.offense_team
                diff_teams = a.chance_side != b.chance_side
                team_bad = (same_pbp and not pipe_same) or ((not same_pbp) and diff_teams and pipe_same)
            if time_bad or team_bad:
                rows.append({"game_id": g, "quarter": q, "prev": a.possession_id, "next": b.possession_id,
                             "time_violation": time_bad, "team_violation": team_bad,
                             "prev_clock_end": a.game_clock_end, "next_clock_start": b.game_clock_start})
    n_pairs = int(sum(max(len(d) - 1, 0) for _, d in u.groupby(["game_id", "quarter"])))
    v = pd.DataFrame(rows, columns=["game_id", "quarter", "prev", "next", "time_violation", "team_violation",
                                    "prev_clock_end", "next_clock_start"])
    v.attrs["n_pairs"] = n_pairs
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prereg", default="configs/3d_prereg.yaml")
    args = ap.parse_args()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / args.prereg).read_text(encoding="utf-8"))
    out = ROOT / args.out
    snap = prepare_output_dir(out)
    print("git:", snap)

    manifest = pd.read_csv(ROOT / cfg["data"]["manifest"], dtype=str)
    games = {Path(f).stem for f in manifest.json_file}
    assert len(games) == 60 and OUT_OF_SCOPE not in games
    pbp_dir = ROOT / cfg["data"]["pbp_dir"]
    check_hashes(pbp_dir, games)
    home_abbr = {Path(r.json_file).stem: r.home for r in manifest.itertuples()}
    away_abbr = {Path(r.json_file).stem: r.away for r in manifest.itertuples()}

    index = pd.read_csv(ROOT / cfg["data"]["index"], dtype={"game_id": str})
    assert set(index.game_id) == games, "index games != manifest"

    all_ch, all_runs, team_rows, period_rows, game_rows = [], [], [], [], []
    for g in sorted(games):
        df, info = P.load_game(pbp_dir / f"{g}.csv")
        assert info["game_id"] == g
        b = P.ChanceBuilder(df, info).build()
        df["chance"] = b.chance_of_row
        ch = b.table()
        all_ch.append(ch)
        runs = index[index.game_id == g]
        j = join_game(runs, df, info, ch, cfg)
        all_runs.append(j)

        dup = int(df.EVENTNUM.duplicated().sum())
        for side in ("home", "visitor"):
            team_id = info[f"{side}_id"]
            derived = int(ch.loc[ch.side == side, "points"].sum()) + b.nonposs[side]
            final = info[f"final_{side}"]
            team_rows.append({
                "game_id": g, "side": side, "team_id": team_id, "abbr": info[f"{side}_abbr"],
                "final_score": final, "derived_points": derived, "diff": derived - final,
                "chance_points": int(ch.loc[ch.side == side, "points"].sum()), "technical_ft_points": b.nonposs[side],
                "misattributed_points": b.misattributed[side], "unattributed_points": b.unattributed[side],
                "usable_run_points": int(j.loc[(j.chance_side == side) & j.drop_reason.isna(), "points"].sum()),
                "all_run_points": int(j.loc[j.chance_side == side, "points"].sum()),
            })
            for p, sc in info["period_scores"].items():
                dp = int(ch.loc[(ch.side == side) & (ch.period <= p), "points"].sum())
                tech = df[(df.ft_kind == "tech") & (df.side == side) & (df.PERIOD <= p)].points.sum()
                period_rows.append({"game_id": g, "side": side, "period": p, "pbp_score": sc[side],
                                    "derived_cum": int(dp + tech), "diff": int(dp + tech - sc[side])})
        u = j[j.drop_reason.isna()]
        game_rows.append({
            "game_id": g, "home": info["home_abbr"], "visitor": info["visitor_abbr"],
            "manifest_home_ok": info["home_abbr"] == home_abbr[g], "manifest_away_ok": info["visitor_abbr"] == away_abbr[g],
            "pbp_events": len(df), "eventnum_duplicates": dup, "chances": len(ch),
            "runs": len(j), "usable": len(u),
            "usable_match_ending": int((u.match == "ending").sum()), "usable_time_only": int((u.match == "time_only").sum()),
            "usable_unmatched": int((u.match == "unmatched").sum()),
            "usable_ending_no_chance": int((u.match == "ending_no_chance").sum()),
            "all_unmatched": int((j.match == "unmatched").sum()),
            **{f"diag_{k}": v for k, v in b.diag.items()},
        })
        print(f"{g}: chances {len(ch)}, usable {len(u)}, ending {game_rows[-1]['usable_match_ending']}")

    chances = pd.concat(all_ch, ignore_index=True)
    runs = pd.concat(all_runs, ignore_index=True)
    team = pd.DataFrame(team_rows)
    period = pd.DataFrame(period_rows)
    per_game = pd.DataFrame(game_rows)
    u = runs[runs.drop_reason.isna()].copy()

    # c3 shot proxy vs PBP FGA
    fga = []
    pbp_cache = {g: P.load_game(pbp_dir / f"{g}.csv")[0] for g in sorted(games)}
    for r in u.itertuples():
        df = pbp_cache[r.game_id]
        ids = {int(x) for x in str(r.event_ids).split(";") if x}
        e = df[df.EVENTNUM.isin(ids) & (df.PERIOD == r.quarter) & df.EVENTMSGTYPE.isin([1, 2])
               & (df.clock >= r.game_clock_end - 1) & (df.clock <= r.game_clock_start + 1)]
        fga.append(len(e) > 0)
    u["pbp_fga"] = fga
    u["proxy_shot"] = u.shot_target_direction.notna()
    tp = int((u.proxy_shot & u.pbp_fga).sum())
    fp = int((u.proxy_shot & ~u.pbp_fga).sum())
    fn = int((~u.proxy_shot & u.pbp_fga).sum())
    tn = int((~u.proxy_shot & ~u.pbp_fga).sum())
    runs = runs.merge(u[["possession_id", "pbp_fga", "proxy_shot"]], on="possession_id", how="left")

    # c4 offense team
    known = u[u.match.isin(["ending", "time_only"]) & u.chance_side.isin(["home", "visitor"]) & u.pipeline_side.notna()]
    known_mis = known.pipeline_side != known.chance_side
    per_game = per_game.merge(
        known.assign(mis=known_mis).groupby("game_id").agg(c4_n=("mis", "size"), c4_mismatch=("mis", "sum")).reset_index(),
        on="game_id", how="left")
    per_game["c4_share"] = per_game.c4_mismatch / per_game.c4_n

    # c5 chain
    chain = chain_check(runs)

    # gate
    n_usable = len(u)
    g1 = float((u.match == "ending").sum() / n_usable)
    exact = team.assign(ok=team["diff"] == 0).groupby("game_id").ok.all()
    g2 = int(exact.sum())
    g3 = float(known_mis.mean())
    gate_cfg = cfg["gate"]
    gate = {
        "g1_matched_ending": {"value": g1, "n": int((u.match == "ending").sum()), "of": n_usable,
                              "threshold": gate_cfg["g1_matched_ending_min"], "pass": g1 >= gate_cfg["g1_matched_ending_min"]},
        "g2_games_exact": {"value": g2, "of": 60, "threshold": gate_cfg["g2_games_exact_min"],
                           "pass": g2 >= gate_cfg["g2_games_exact_min"]},
        "g3_offense_mismatch": {"value": g3, "n": int(known_mis.sum()), "of": int(len(known)),
                                "threshold": gate_cfg["g3_offense_mismatch_max"], "pass": g3 <= gate_cfg["g3_offense_mismatch_max"]},
    }
    gate["all_pass"] = all(v["pass"] for v in gate.values())

    for name, d in [("chances", chances), ("runs_joined", runs), ("team_points", team), ("period_points", period),
                    ("per_game", per_game), ("chain_violations", chain)]:
        d.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")

    scope = scan_out_of_scope([ROOT / "data" / "real", ROOT / "outputs", ROOT / "runs"],
                              [ROOT / "outputs" / "3.5b" / "private"])
    (out / "out_of_scope_0021500503.json").write_text(json.dumps(scope, indent=2), encoding="utf-8")

    summary = {
        "git": snap, "prereg": args.prereg, "prereg_version": cfg["version"],
        "games": 60, "runs": len(runs), "usable": n_usable, "chances": len(chances),
        "match_counts_usable": u.match.value_counts().to_dict(), "match_counts_all": runs.match.value_counts().to_dict(),
        "c1_team_rows_exact": int((team["diff"] == 0).sum()), "c1_games_exact": g2,
        "c1_misattributed_total": int(team.misattributed_points.sum()), "c1_unattributed_total": int(team.unattributed_points.sum()),
        "c1_coverage_usable_points": int(team.usable_run_points.sum()), "c1_coverage_all_run_points": int(team.all_run_points.sum()),
        "c1_final_points_total": int(team.final_score.sum()),
        "c2_period_rows": len(period), "c2_period_rows_exact": int((period["diff"] == 0).sum()),
        "c3": {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / (tp + fp) if tp + fp else None,
               "recall": tp / (tp + fn) if tp + fn else None},
        "c4": {"n": int(len(known)), "mismatch": int(known_mis.sum()), "share": g3},
        "c5": {"pairs": chain.attrs["n_pairs"], "time_violations": int(chain.time_violation.sum()),
               "team_violations": int(chain.team_violation.sum()),
               "pbp_evidence_mismatch": int(per_game.diag_evidence_mismatch.sum())},
        "diag_totals": {c: int(per_game[c].sum()) for c in per_game.columns if c.startswith("diag_")},
        "eventnum_duplicates": int(per_game.eventnum_duplicates.sum()),
        "manifest_team_check": {"home_ok": int(per_game.manifest_home_ok.sum()), "away_ok": int(per_game.manifest_away_ok.sum())},
        "out_of_scope": scope, "gate": gate, "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
