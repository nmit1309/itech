"""
Phase 3.5a, step 3: weak-label profile of the 8 top-seed teams (construct check, not accuracy).

WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.
Expectations are in docs/team_expectations.md (committed before this script was run).

Usage: python scripts/team_profile.py --out runs/weak_baselines_35a
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from smartcoach.config import load_config
from smartcoach.evaluation import team_profile as tp
from smartcoach.training.weak_baselines import WEAK_ONLY_BANNER

ROOT = Path(__file__).resolve().parents[1]
FPS = 5

# Copied from docs/team_expectations.md (K1-K5); +1 high, -1 low, absent = 0
EXPECTATIONS = {
    "K1 fast_break": ("fast_break", {"GSW": 1, "SAS": -1, "CLE": 1}),
    "K2 tempo (median_s, +1 = slow)": ("median_s", {"TOR": 1, "SAS": 1, "GSW": -1}),
    "K3 pick_and_roll": ("pick_and_roll", {"LAC": 1, "MIA": 1, "OKC": 1, "TOR": 1, "CLE": 1, "GSW": -1}),
    "K4 motion_offense": ("motion_offense", {"GSW": 1, "SAS": 1, "ATL": 1, "OKC": -1, "TOR": -1}),
    "K5 isolation": ("isolation", {"OKC": 1, "TOR": 1, "GSW": -1}),
}
SCHEMES = {"switch-heavy": ["GSW", "ATL"], "hedge/funnel/drop": ["MIA", "TOR", "LAC"]}


def write_csv(df: pd.DataFrame, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(f"# {WEAK_ONLY_BANNER}\n")
        df.to_csv(f, index=False)


def fmt(df: pd.DataFrame, measures) -> pd.DataFrame:
    out = df[["team", "games", "n"]].copy()
    for m in measures:
        scale = 1 if m == "median_s" else 100
        unit = "s" if m == "median_s" else "%"
        out[m] = [f"{r[m] * scale:.1f} [{r[m + '_lo'] * scale:.1f}, {r[m + '_hi'] * scale:.1f}]{unit}" for _, r in df.iterrows()]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pos_cfg = load_config(ROOT / "configs" / "possession.yaml")
    index = pd.read_csv(ROOT / pos_cfg["output"]["index"], usecols=["game_id", "possession_id", "offense_team"],
                        dtype={"game_id": str, "possession_id": str}, encoding="utf-8")
    weak = pd.read_csv(ROOT / "data" / "real" / "weak_labels.csv", usecols=["possession_id", "game_id", "label", "T"],
                       dtype={"possession_id": str, "game_id": str}, encoding="utf-8")
    df = weak.merge(index.drop(columns=["game_id"]), on="possession_id", how="left", validate="one_to_one")
    if df["offense_team"].isna().any():
        raise ValueError("possessions missing from the index")
    df["seconds"] = df["T"] / FPS
    teams = tp.team_table(ROOT / pos_cfg["extraction"]["out_dir"], df["game_id"])
    df = tp.attach_teams(df, teams)
    print(WEAK_ONLY_BANNER)
    print(f"possessions {len(df)}, games {df.game_id.nunique()}, teams {teams.team.nunique()}")

    measures = tp.LABELS + ["median_s"]
    off = tp.profile(df, "team", tp.TOP8, measures)
    write_csv(off, out / "team_offense_profile.csv")
    league = {m: (df["seconds"].median() if m == "median_s" else (df["label"] == m).mean()) for m in measures}
    print("\n## Offense (possessions the team attacks): value [95% CI bootstrap by game, 2000 reps]; ~4 games/team => wide CI")
    print(fmt(off, measures).to_string(index=False))
    print("league (60 games):", {k: round(float(v) * (1 if k == "median_s" else 100), 2) for k, v in league.items()})

    print("\n## Spearman expected direction (+1/0/-1 over 8 teams) vs observed; qualitative only, no p-value")
    rows = []
    for name, (measure, exp) in EXPECTATIONS.items():
        obs = dict(zip(off["team"], off[measure]))
        rho = tp.spearman(exp, obs, tp.TOP8)
        good, total = tp.pair_concordance(exp, obs)
        rows.append({"expectation": name, "measure": measure, "spearman": round(rho, 3), "pairs_ordered": f"{good}/{total}",
                     "observed_rank_high_to_low": " > ".join(sorted(tp.TOP8, key=lambda t: -obs[t]))})
    sp = pd.DataFrame(rows)
    write_csv(sp, out / "team_spearman.csv")
    print(sp.to_string(index=False))

    print("\n## EXPLORATORY: possessions where the team DEFENDS, by scheme (description only)")
    deff = tp.profile(df, "opp_team", tp.TOP8, ["pick_and_roll", "ambiguous"])
    write_csv(deff, out / "team_defense_profile.csv")
    print(fmt(deff, ["pick_and_roll", "ambiguous"]).to_string(index=False))
    for scheme, members in SCHEMES.items():
        sub = df[df["opp_team"].isin(members)]
        print(f"{scheme} {members}: n={len(sub)}, games={sub.game_id.nunique()}, "
              f"pick_and_roll {100 * (sub.label == 'pick_and_roll').mean():.1f}%, ambiguous {100 * (sub.label == 'ambiguous').mean():.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
