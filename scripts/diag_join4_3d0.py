"""
3d-0, join 4, STEP 1: diagnosis only (no new join). Reads the LOCKED join_run2 output (sha256 checked against
reports/3d0/2c_v2/output_sha256.txt), the PBP files (hash-checked), and the join_run3 validation table
(reports/3d0/2c_v3/valid1). Reads no hand label, no tactic, no PPP / points column, nothing of 3d-2.

Classifies the 1926 usable runs that join_run2 did not match (894 ambiguous_match + 1032 unmatched) by cause,
measures the clock offset per game and per period, maps the join-3 tie-break errors to those classes, and
estimates the G1 ceiling if every class with a clear fix were fixed.

    python scripts/diag_join4_3d0.py --out outputs/3d0/diag4_<n>

Candidate set = join_v2 (same period, candidate type, no technical FT, pbp_clock - game_clock_end in
[-2.8, 1.4], row inside a chance); the script recomputes it and stops if n_candidates / n_candidate_chances differ
from join_run2 for any run.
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
from smartcoach.training.weak_baselines import prepare_output_dir  # noqa: E402
from join_pbp_3d0 import check_hashes  # noqa: E402

RUN2 = ROOT / "outputs/3d0/join_run2"
RUN2_SHA = ROOT / "reports/3d0/2c_v2/output_sha256.txt"
VALID3 = ROOT / "outputs/3d0/tiebreak_valid1/validation_runs.csv"
VALID3_SHA = ROOT / "reports/3d0/2c_v3/valid1/output_sha256.txt"
TAIL = 1.2          # s beyond each window edge counted as "just outside" (about one per-game IQR of run-2 offsets)
WIDE = 4.0          # s on each side of the window edges scanned for any PBP event
NEUTRAL_DEAD = {P.SUB, P.REPLAY, P.REB}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sha(path: Path, sha_file: Path) -> None:
    want = {ln.split()[1].lstrip("*"): ln.split()[0] for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    got = sha256(path)
    if want.get(path.name) != got:
        raise SystemExit(f"STOP: sha256 of {path} = {got} != {sha_file}")


def q(s, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    s = pd.Series(s).dropna()
    return {str(k): round(float(v), 3) for k, v in s.quantile(list(qs)).items()} if len(s) else {}


def ids3(d: pd.DataFrame, n=3):
    return list(d.possession_id.head(n))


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

    check_sha(RUN2 / "runs_joined.csv", RUN2_SHA)
    check_sha(RUN2 / "chances.csv", RUN2_SHA)
    check_sha(VALID3, VALID3_SHA)
    jv = cfg["join_v2"]
    lo, hi = jv["clock_window_s"]
    types = jv["candidate_types"]
    rank = {t: k for k, t in enumerate(types)}
    centre_v2 = -0.7375   # join_v2.window_choice centre

    runs = pd.read_csv(RUN2 / "runs_joined.csv", dtype={"game_id": str}, usecols=lambda c: c != "points")
    u = runs[runs.drop_reason.isna()].copy()
    n_usable = len(u)
    assert n_usable == 12089
    ending = u[u.match == "ending"]
    n_end = len(ending)

    # ------------------------------------------------ clock offset of run-2 ending runs, per game and per period
    gstat = ending.groupby("game_id").end_clock_diff.agg(
        median="median", iqr=lambda s: s.quantile(.75) - s.quantile(.25), n="size").reset_index()
    gpstat = ending.groupby(["game_id", "quarter"]).end_clock_diff.agg(
        median="median", iqr=lambda s: s.quantile(.75) - s.quantile(.25), n="size").reset_index()
    gp_med = gpstat.set_index(["game_id", "quarter"])["median"]
    g_med = gstat.set_index("game_id")["median"]

    manifest = pd.read_csv(ROOT / cfg["data"]["manifest"], dtype=str)
    games = {Path(f).stem for f in manifest.json_file}
    pbp_dir = ROOT / cfg["data"]["pbp_dir"]
    check_hashes(pbp_dir, games)

    rows = []
    for g in sorted(games):
        df, info = P.load_game(pbp_dir / f"{g}.csv")
        b = P.ChanceBuilder(df, info).build()
        df["chance"] = b.chance_of_row
        ch = b.table().set_index("chance")
        plen = {p: (cfg["units"]["regular_period_s"] if p <= 4 else cfg["units"]["overtime_period_s"])
                for p in df.PERIOD.unique()}
        cand_all = df[df.EVENTMSGTYPE.isin(types) & (df.ft_kind != "tech")]
        for run in u[(u.game_id == g) & (u.match != "ending")].itertuples():
            per = df[df.PERIOD == run.quarter]
            cp = cand_all[cand_all.PERIOD == run.quarter]
            d = cp.clock - run.game_clock_end
            c = cp[(d >= lo) & (d <= hi)]
            n_c = len(c)
            c = c[c.chance >= 0].assign(d=lambda x: x.clock - run.game_clock_end)
            chs = sorted(set(c.chance))
            if n_c != run.n_candidates or len(chs) != run.n_candidate_chances:
                raise SystemExit(f"STOP: candidates of {run.possession_id} differ from join_run2")
            rec = {"game_id": g, "possession_id": run.possession_id, "quarter": int(run.quarter),
                   "game_clock_start": run.game_clock_start, "game_clock_end": run.game_clock_end,
                   "match_run2": run.match, "n_candidates": n_c, "n_candidate_chances": len(chs),
                   "in_E": bool(run.in_E), "proxy_shot": bool(run.proxy_shot), "pbp_fga": bool(run.pbp_fga),
                   "v1_answer": run.v1_ending_chance, "pipeline_side": run.pipeline_side,
                   "control_confidence": run.control_confidence}
            # overlapping flags
            near = per[(per.clock - run.game_clock_end >= lo - WIDE) & (per.clock - run.game_clock_end <= hi + WIDE)]
            rec["boundary"] = bool(run.game_clock_end <= -lo or run.game_clock_start >= plen[run.quarter] + lo)
            rec["near_timeout_sub"] = bool(near.EVENTMSGTYPE.isin([P.SUB, P.TIMEOUT]).any())
            gpm = gp_med.get((g, run.quarter), g_med[g])
            rec["gp_offset"] = float(gpm)
            rec["offset_shift"] = float(gpm - centre_v2)
            # re-centred window on the game x period median offset (same width)
            sl, sh = lo + rec["offset_shift"], hi + rec["offset_shift"]
            cr = cp[(d >= sl) & (d <= sh) & (cp.chance >= 0)]
            rec["recentred_chances"] = len(set(cr.chance))
            if run.match == "ambiguous_match":
                close = c[c.EVENTNUM.values == ch.loc[c.chance, "end_eventnum"].values]
                close_ch = sorted(set(close.chance))
                sides = {ch.loc[k, "side"] for k in close_ch}
                rec["n_closing_chances"] = len(close_ch)
                rec["closing_same_side"] = len(sides) == 1
                rec["types_by_chance"] = json.dumps({int(k): sorted(int(t) for t in c[c.chance == k].EVENTMSGTYPE) for k in chs})
                if len(chs) == 1:
                    cls = "A0_one_chance_team_conflict"
                elif len(close_ch) == 1:
                    cls = "A1_one_closing_chance"
                elif len(sides) == 1:
                    cls = "A2_closing_same_team"
                else:
                    cls = "A3_closing_two_teams"
                # earliest closing candidate in time (largest PBP clock), then file row
                e = close.sort_values(["clock", "row"], ascending=[False, True]).iloc[0] if len(close) else None
                rec["pick_earliest_closing"] = int(e.chance) if e is not None else np.nan
                rec["pick_first_chance"] = int(chs[0])
                rec["pick_nearest_offset"] = int(c.assign(m=(c.d - gpm).abs()).sort_values(["m", "row"]).iloc[0].chance)
                rec["pick_is_fga_or_shooting"] = bool(e is not None and (e.EVENTMSGTYPE in (P.MADE, P.MISS)
                                                                         or P.run_outcome(e) == "fouled"))
                rec["chance_order"] = (",".join(str(int(k) - int(chs[0])) for k in chs))
            else:
                dd = (cp.clock - run.game_clock_end)
                nearest = dd.iloc[dd.abs().values.argmin()] if len(dd) else np.nan
                rec["nearest_candidate_diff"] = float(nearest)
                in_tail = cp[((dd >= lo - TAIL) & (dd < lo)) | ((dd > hi) & (dd <= hi + TAIL))]
                in_tail = in_tail[in_tail.chance >= 0]
                rec["tail_chances"] = len(set(in_tail.chance))
                far = cp[(dd >= -9) & (dd < -5) & (cp.chance >= 0)]
                rec["far_band_chances"] = len(set(far.chance))
                any_wide = near
                fga_wide = per[per.EVENTMSGTYPE.isin([P.MADE, P.MISS]) & (per.clock >= run.game_clock_end + lo - WIDE)
                               & (per.clock <= run.game_clock_start + hi)]
                rec["fga_in_run_span"] = len(fga_wide) > 0
                rec["wide_types"] = ",".join(str(int(t)) for t in sorted(set(any_wide.EVENTMSGTYPE)))
                if n_c > 0:
                    cls = "U0_candidate_outside_chance"
                elif rec["recentred_chances"] == 1:
                    cls = "U1_systematic_offset"
                elif rec["tail_chances"] >= 1:
                    cls = "U2_just_outside_window"
                elif len(any_wide) and set(any_wide.EVENTMSGTYPE) <= NEUTRAL_DEAD | {P.TIMEOUT}:
                    cls = "U3_dead_ball_only_sub_reb"
                elif run.proxy_shot and not rec["fga_in_run_span"]:
                    cls = "U4_shot_in_tracking_no_pbp_fga"
                else:
                    cls = "U5_no_pbp_event_other"
            rec["cls"] = cls
            rows.append(rec)
        print(g, "done")

    x = pd.DataFrame(rows)
    assert len(x) == n_usable - n_end == 1926

    # ------------------------------------------------ join-3 tie-break errors by class
    v3 = pd.read_csv(VALID3, dtype={"game_id": str})
    v3 = v3.merge(x[["possession_id", "cls", "chance_order", "pick_earliest_closing"]], on="possession_id", how="left")
    v3["correct"] = v3.resolved & (v3.chance_v3 == v3.answer)
    v3["wrong_later"] = v3.resolved & (v3.chance_v3 > v3.answer)
    v3["wrong_earlier"] = v3.resolved & (v3.chance_v3 < v3.answer)
    v3_tab = v3.groupby("cls").agg(n=("possession_id", "size"), resolved=("resolved", "sum"), correct=("correct", "sum"),
                                   wrong_later=("wrong_later", "sum"), wrong_earlier=("wrong_earlier", "sum")).reset_index()

    # ------------------------------------------------ class table with 3 example ids
    tab = (x.groupby("cls").agg(n=("possession_id", "size"), in_E=("in_E", "sum"), boundary=("boundary", "sum"),
                                near_timeout_sub=("near_timeout_sub", "sum"), proxy_shot=("proxy_shot", "sum"))
           .reset_index())
    tab["share_of_usable"] = tab.n / n_usable
    tab["share_of_unjoined"] = tab.n / len(x)
    tab["examples"] = [";".join(ids3(x[x.cls == c].sort_values("possession_id"))) for c in tab.cls]

    # ------------------------------------------------ eventId agreement of deterministic picks (ambiguous)
    a = x[x.match_run2 == "ambiguous_match"]
    ak = a[a.v1_answer.notna()]
    picks = {}
    for p in ["pick_earliest_closing", "pick_first_chance", "pick_nearest_offset"]:
        picks[p] = {"n_answered": len(ak), "agree": int((ak[p] == ak.v1_answer).sum()),
                    "share": round(float((ak[p] == ak.v1_answer).mean()), 4),
                    "by_cls": {c: [int((g_[p] == g_.v1_answer).sum()), len(g_)] for c, g_ in ak.groupby("cls")}}
    # answer windows bias: share of answered runs whose answer is the first candidate chance
    # tracking shot proxy vs picked event (earliest closing)
    proxy_vs_pick = pd.crosstab(a.proxy_shot, a.pick_is_fga_or_shooting).to_dict()

    # ------------------------------------------------ per-game offset vs unjoined share
    pg = u.groupby("game_id").agg(usable=("possession_id", "size"),
                                  unjoined=("match", lambda s: int((s != "ending").sum())),
                                  unmatched=("match", lambda s: int((s == "unmatched").sum())),
                                  ambiguous=("match", lambda s: int((s == "ambiguous_match").sum()))).reset_index()
    pg = pg.merge(gstat, on="game_id")
    pg["unjoined_share"] = pg.unjoined / pg.usable
    corr = {c: round(float(pg["median"].corr(pg[c] / pg.usable, method="spearman")), 3) for c in ["unjoined", "unmatched", "ambiguous"]}
    corr_iqr = {c: round(float(pg["iqr"].corr(pg[c] / pg.usable, method="spearman")), 3) for c in ["unjoined", "unmatched", "ambiguous"]}
    within_game_range = gpstat.groupby("game_id")["median"].agg(lambda s: s.max() - s.min())

    # ------------------------------------------------ unmatched: nearest candidate distribution, background density
    um = x[x.match_run2 == "unmatched"]
    bands = pd.cut(um.nearest_candidate_diff, [-1e9, -10, -5, lo - TAIL, lo, hi, hi + TAIL, 5, 10, 1e9]).value_counts().sort_index()

    # ------------------------------------------------ G1 ceiling
    ceil = {}
    fix_amb = a[a.cls != "A0_one_chance_team_conflict"]
    fix_off = um[um.cls == "U1_systematic_offset"]
    fix_tail = um[um.cls == "U2_just_outside_window"]
    not_fix = x[~x.possession_id.isin(set(fix_amb.possession_id) | set(fix_off.possession_id) | set(fix_tail.possession_id))]
    need92 = int(np.ceil(0.92 * n_usable))
    ceil["need_ending_for_92pct"] = need92
    ceil["need_ending_for_90pct"] = int(np.ceil(0.90 * n_usable))
    ceil["run2_ending"] = n_end
    ceil["fixable"] = {"ambiguous_A1_A3": len(fix_amb), "U1_systematic_offset": len(fix_off), "U2_just_outside": len(fix_tail)}
    ceil["not_fixable"] = not_fix.cls.value_counts().to_dict()
    ceil["ceiling_coverage"] = (n_end + len(fix_amb) + len(fix_off) + len(fix_tail)) / n_usable
    ceil["ceiling_coverage_ambiguous_only"] = (n_end + len(fix_amb)) / n_usable
    # Tail band [lo-TAIL, lo) U (hi, hi+TAIL] holds true ending events AND unrelated events of other chances.
    # Background = candidate-chance rate in a far band of the same unmatched runs, d in [-9, -5) (4 s, PBP later),
    # scaled to the tail width (2 x TAIL). Expected unrelated hits among U2 = rate x 2 TAIL x n unmatched.
    n_um = len(um)
    bg_rate = float(um.far_band_chances.sum()) / (4.0 * n_um)
    ceil["tail_background"] = {"far_band_s": [-9, -5], "chance_hits": int(um.far_band_chances.sum()),
                               "rate_per_s_per_run": round(bg_rate, 4),
                               "expected_unrelated_in_tail": round(bg_rate * 2 * TAIL * n_um, 1)}
    ceil["eventid_agreement_earliest_closing"] = None  # filled below
    summary = {
        "git": snap, "exploratory": True, "step": "join 4, step 1: diagnosis only (no join)",
        "run2_sha_checked": True, "valid3_sha_checked": True,
        "usable": n_usable, "run2_ending": n_end, "unjoined": len(x),
        "unjoined_by_match": x.match_run2.value_counts().to_dict(),
        "classes": tab.drop(columns="examples").set_index("cls").to_dict("index"),
        "examples": dict(zip(tab.cls, tab.examples)),
        "flags_all_unjoined": {"boundary": int(x.boundary.sum()), "near_timeout_sub": int(x.near_timeout_sub.sum())},
        "offset": {
            "per_game_median_q": q(gstat["median"], (0, .25, .5, .75, 1)),
            "per_game_iqr_q": q(gstat["iqr"], (0, .25, .5, .75, 1)),
            "per_period_median_q": q(gpstat["median"], (0, .05, .25, .5, .75, .95, 1)),
            "within_game_range_of_period_medians_q": q(within_game_range, (0, .5, .9, 1)),
            "games_with_period_median_outside_v2_centre_pm_0p7": int((gpstat["median"].sub(centre_v2).abs() > 0.7).groupby(gpstat.game_id).any().sum()),
            "spearman_game_median_vs_share": corr, "spearman_game_iqr_vs_share": corr_iqr,
            "recentred_resolves_ambiguous": int((a.recentred_chances == 1).sum()),
            "recentred_resolves_unmatched": int((um.recentred_chances == 1).sum()),
        },
        "unmatched_nearest_candidate_bands": {str(k): int(v) for k, v in bands.items()},
        "unmatched_nearest_candidate_q": q(um.nearest_candidate_diff),
        "unmatched_proxy_vs_fga_in_span": pd.crosstab(um.proxy_shot, um.fga_in_run_span).to_dict(),
        "ambiguous_picks_vs_eventid_answer": picks,
        "ambiguous_answer_is_first_chance_by_n_chances": {int(k): [int((g_.pick_first_chance == g_.v1_answer).sum()), len(g_)]
                                                           for k, g_ in ak.groupby("n_candidate_chances")},
        "ambiguous_proxy_shot_vs_pick_is_fga_or_shooting": {str(k): {str(kk): int(vv) for kk, vv in v.items()} for k, v in proxy_vs_pick.items()},
        "join3_errors_by_class": v3_tab.to_dict("records"),
        "join3_totals": {"n": len(v3), "resolved": int(v3.resolved.sum()), "correct": int(v3.correct.sum()),
                         "wrong_later": int(v3.wrong_later.sum()), "wrong_earlier": int(v3.wrong_earlier.sum())},
        "ceiling": {**ceil, "eventid_agreement_earliest_closing": picks["pick_earliest_closing"]["share"],
                    # adjusted = coverage minus expected wrong fixes (ambiguous x (1 - eventId agreement), tail background)
                    # U1 and U2 are both zero-candidate runs caught by a shifted / widened band: background applies to both
                    "ceiling_adjusted": (n_end + len(fix_amb) * picks["pick_earliest_closing"]["share"]
                                         + max(0.0, len(fix_off) + len(fix_tail)
                                               - ceil["tail_background"]["expected_unrelated_in_tail"])) / n_usable},
        "g2_note": "G2 60/60 (all scoring events present and correctly summed); a missing ending event can only be non-scoring.",
        "seconds": round(time.perf_counter() - t0, 1),
    }
    x.to_csv(out / "unjoined_runs.csv", index=False, encoding="utf-8")
    tab.to_csv(out / "classes.csv", index=False, encoding="utf-8")
    gstat.to_csv(out / "offset_per_game.csv", index=False, encoding="utf-8")
    gpstat.to_csv(out / "offset_per_period.csv", index=False, encoding="utf-8")
    pg.to_csv(out / "unjoined_per_game.csv", index=False, encoding="utf-8")
    v3.to_csv(out / "join3_validation_by_class.csv", index=False, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    with open(out / "output_sha256.txt", "w", encoding="utf-8") as f:
        for p in sorted(out.glob("*")):
            if p.name != "output_sha256.txt":
                f.write(f"{sha256(p)} *{p.name}\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
