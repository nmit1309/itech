"""Build unlabeled possessions from extracted SportVU JSON, one game at a time, and print the stats."""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data.dataset import split_by_game
from smartcoach.data.possession import FRAGMENT, process_game
from smartcoach.data.sportvu import parse_game

ROOT = Path(__file__).resolve().parents[1]


def describe(values) -> str:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return "n=0"
    return (f"n={len(v)} min={v.min():.0f} p5={np.percentile(v, 5):.1f} median={np.median(v):.1f} "
            f"p95={np.percentile(v, 95):.1f} max={v.max():.0f}")


def direction_consistency(audits: list[dict]) -> dict:
    """Do the independent per team majorities obey the rules of the game?"""
    opposite = opposite_total = same_half = same_half_total = flip = flip_total = 0
    for audit in audits:
        votes = {tuple(map(int, k.split("_"))): d for k, d in audit["independent_directions"].items()}
        teams = {t for t, _ in votes}
        for quarter in {q for _, q in votes}:
            pair = [votes[(t, quarter)] for t in teams if (t, quarter) in votes]
            if len(pair) == 2:
                opposite_total += 1
                opposite += pair[0] != pair[1]
        for team in teams:
            for a, b in ((1, 2), (3, 4)):
                if (team, a) in votes and (team, b) in votes:
                    same_half_total += 1
                    same_half += votes[(team, a)] == votes[(team, b)]
            if (team, 2) in votes and (team, 3) in votes:
                flip_total += 1
                flip += votes[(team, 2)] != votes[(team, 3)]
    return {
        "teams_opposite_in_quarter": f"{opposite}/{opposite_total}",
        "same_basket_within_half": f"{same_half}/{same_half_total}",
        "basket_flips_at_halftime": f"{flip}/{flip_total}",
    }


def print_stats(index: pd.DataFrame, audits: list[dict], cfg: dict) -> None:
    usable = index[index["drop_reason"].isna()]
    real = index[index["drop_reason"] != FRAGMENT]

    print("\n=== Per game ===")
    per_game = pd.DataFrame(audits).set_index("game_id")[
        ["n_moments", "n_frames", "complete_ratio", "n_conflicts", "shot_clock_null_ratio", "live_frame_ratio", "game_seconds"]
    ]
    per_game["runs"] = index.groupby("game_id").size()
    per_game["usable"] = usable.groupby("game_id").size()
    per_game["usable"] = per_game["usable"].fillna(0).astype(int)
    # Runs never formed (no shot clock) are absent from the index, so this is the honest coverage
    per_game["clock_coverage"] = (usable.groupby("game_id")["T"].sum() / cfg["target_fps"] / per_game["game_seconds"]).fillna(0)
    print(per_game.round(4).to_string())
    no_clock = per_game[per_game["shot_clock_null_ratio"] > 0.2]
    print("games with over 20% null shot clock:", no_clock["shot_clock_null_ratio"].round(4).to_dict())
    print(f"game time covered by usable possessions: "
          f"{(usable['T'].sum() / cfg['target_fps']) / per_game['game_seconds'].sum():.2%}; "
          f"games with at least one usable possession: {(per_game['usable'] > 0).sum()}/{len(per_game)}")
    print("frames complete 10+1:", f"min {per_game['complete_ratio'].min():.4f} median {per_game['complete_ratio'].median():.4f}")

    print("\n=== Item 5 ===")
    print(f"runs: {len(index)}; fragments < 0.5 s: {(index['drop_reason'] == FRAGMENT).sum()}; "
          f"candidates: {len(real)}; usable: {len(usable)} "
          f"({len(usable) / len(real):.2%} of candidates, {len(usable) / len(index):.2%} of runs)")
    print("usable per game:", describe(per_game["usable"]))
    print("T usable:", describe(usable["T"]))
    print("drop reasons:")
    print(index["drop_reason"].fillna("usable").value_counts().to_string())
    print("per quarter (usable / candidates):")
    print(pd.DataFrame({"usable": usable.groupby("quarter").size(),
                        "candidates": real.groupby("quarter").size()}).fillna(0).astype(int).to_string())
    print(f"games with overtime: {index[index['quarter'] > 4]['game_id'].nunique()}")
    ratios = usable["interp_ratio"]
    print(f"interp_ratio usable: mean {ratios.mean():.4f} max {ratios.max():.4f}; "
          f"possessions with any interpolation: {(ratios > 0).mean():.2%}")

    print("\n=== Definition of a possession: method A vs B ===")
    groups = index[index["drop_reason"] != FRAGMENT].groupby("team_possession_id")
    b_all_usable = groups["drop_reason"].apply(lambda r: r.isna().all())
    b_t = usable.groupby("team_possession_id")["T"].sum()
    print("A (one continuous run per possession, the saved tensors):",
          f"candidates/game {len(real) / len(audits):.1f}, usable/game {len(usable) / len(audits):.1f}; T {describe(usable['T'])}")
    print("B (consecutive runs of one team merged, concatenated across dead balls):",
          f"groups/game {len(groups) / len(audits):.1f}, groups with all runs usable/game {b_all_usable.sum() / len(audits):.1f}; T {describe(b_t)}")
    print(f"runs per B group: {describe(groups.size())}; B groups with more than one run: {(groups.size() > 1).mean():.2%}")

    print("\n=== Offense and direction audit (usable possessions) ===")
    print(f"control confidence: {describe(usable['control_confidence'] * 100)} (percent)")
    print(f"raw half of the ball agrees with the resolved direction: "
          f"{(usable['raw_direction'] == usable['attack_direction_source']).mean():.2%}")
    print("rule consistency of independent majorities:", direction_consistency(audits))
    shots = usable[usable["shot_target_direction"].notna()]
    target = shots["shot_target_direction"] == shots["attack_direction_source"]
    release_side = np.sign(shots["shot_release_x"] - 47) == shots["attack_direction_source"]
    print(f"possessions with a detected last shot: {len(shots)}/{len(usable)} ({len(shots) / len(usable):.2%})")
    print(f"direction matches targeted rim of last shot: {target.sum()}/{len(shots)} ({target.mean():.2%})")
    print(f"direction matches release half of last shot: {release_side.sum()}/{len(shots)} ({release_side.mean():.2%})")
    late = shots["shot_seconds_after_start"] >= cfg["shot_rebound_window_s"]
    print(f"same, excluding rim height in the first {cfg['shot_rebound_window_s']} s of the run (usually the rebound): "
          f"targeted rim {target[late].sum()}/{late.sum()} ({target[late].mean():.2%}), "
          f"release half {release_side[late].sum()}/{late.sum()} ({release_side[late].mean():.2%}); "
          f"inside the window: {target[~late].sum()}/{(~late).sum()} ({target[~late].mean():.2%})")

    print("\n=== Event boundary agreement (no play-by-play in the JSON; measurement only) ===")
    n = sum(a["n"] for a in audits)
    near = sum(a["near_event"] for a in audits)
    shifted = sum(a["near_event_shifted"] for a in audits)
    print(f"run starts within 1 s of an event boundary: {near}/{n} ({near / n:.2%}); "
          f"same times shifted +7 s (chance baseline): {shifted}/{n} ({shifted / n:.2%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "possession.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, output = config["possession"], config["output"]

    # The manifest decides which games count: data/real/raw may still hold excluded games
    extraction = config["extraction"]
    games = pd.read_csv(ROOT / extraction["manifest"], dtype=str)
    paths = sorted(ROOT / extraction["out_dir"] / name for name in games["json_file"])
    possessions, rows, audits = [], [], []
    started = time.perf_counter()
    for number, path in enumerate(paths, 1):
        t0 = time.perf_counter()
        frames = parse_game(path)
        game_possessions, game_rows, audit = process_game(frames, cfg)
        del frames
        possessions.extend(game_possessions)
        rows.extend(game_rows)
        audits.append(audit)
        print(f"{number:2d}/{len(paths)} {path.stem}: runs {len(game_rows)} usable {len(game_possessions)} "
              f"complete {audit['complete_ratio']:.4f} {time.perf_counter() - t0:.1f} s", flush=True)

    index = pd.DataFrame(rows)
    index["offense_team"] = index["offense_team"].astype("Int64")
    (ROOT / output["possessions"]).parent.mkdir(parents=True, exist_ok=True)
    with (ROOT / output["possessions"]).open("wb") as f:
        pickle.dump(possessions, f)
    index.to_csv(ROOT / output["index"], index=False, encoding="utf-8")
    with (ROOT / output["audit"]).open("w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)

    print(f"\nprocessed {len(paths)} games in {(time.perf_counter() - started) / 60:.1f} min; "
          f"pkl {(ROOT / output['possessions']).stat().st_size / 1e6:.1f} MB")
    print_stats(index, audits, cfg)

    data_config = load_config(ROOT / "configs" / "data.yaml")
    ratios = (data_config["train_ratio"], data_config["val_ratio"], data_config["test_ratio"])
    print("\n=== Split by game ===")
    parts = split_by_game(possessions, ratios, seed=data_config["seed"])
    for name, part in zip(("train", "val", "test"), parts):
        print(f"{name}: {len({p.game_id for p in part})} games, {len(part)} possessions")


if __name__ == "__main__":
    main()
