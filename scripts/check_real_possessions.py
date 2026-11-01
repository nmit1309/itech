"""Draw random real possessions after direction normalization, for review by hand."""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT

ROOT = Path(__file__).resolve().parents[1]
OFFENSE_COLOR = "#2563EB"
DEFENSE_COLOR = "#E8590C"
INK = "#1F2328"
MUTED = "#8A9099"
RIM_OFFSET_FT = 5.25


def draw_court(ax) -> None:
    ax.plot([0, COURT_LENGTH_FT, COURT_LENGTH_FT, 0, 0], [0, 0, COURT_WIDTH_FT, COURT_WIDTH_FT, 0], color=MUTED, lw=0.8)
    ax.plot([COURT_LENGTH_FT / 2] * 2, [0, COURT_WIDTH_FT], color=MUTED, lw=0.6)
    for x in (RIM_OFFSET_FT, COURT_LENGTH_FT - RIM_OFFSET_FT):
        ax.plot(x, COURT_WIDTH_FT / 2, "o", mfc="none", mec=MUTED, ms=5)
    ax.set_xlim(-3, COURT_LENGTH_FT + 3)
    ax.set_ylim(-3, COURT_WIDTH_FT + 3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_possession(ax, trajectory: np.ndarray) -> None:
    draw_court(ax)
    for player in range(5, 10):
        ax.plot(*trajectory[:, player].T, color=DEFENSE_COLOR, lw=0.7, alpha=0.75)
    for player in range(5):
        ax.plot(*trajectory[:, player].T, color=OFFENSE_COLOR, lw=0.7, alpha=0.75)
    ax.plot(*trajectory[:, 10].T, color=INK, lw=1.3)
    ax.plot(*trajectory[0, :5].T, "o", color=OFFENSE_COLOR, ms=3)
    ax.plot(*trajectory[0, 5:10].T, "o", color=DEFENSE_COLOR, ms=3)
    ax.plot(*trajectory[0, 10], "o", color=INK, ms=4)
    ax.plot(*trajectory[-1, 10], "X", color=INK, ms=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "possession.yaml"))
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(ROOT / "docs" / "figures" / "stage34b_direction_check.png"))
    args = parser.parse_args()
    config = load_config(args.config)
    output = config["output"]
    rebound_window = config["possession"]["shot_rebound_window_s"]

    with (ROOT / output["possessions"]).open("rb") as f:
        possessions = pickle.load(f)
    index = pd.read_csv(ROOT / output["index"], dtype={"game_id": str}).set_index("possession_id")

    rng = np.random.default_rng(args.seed)
    picks = sorted(rng.choice(len(possessions), size=args.n, replace=False).tolist())

    cols = 4
    rows = int(np.ceil(args.n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 2.25), dpi=120)
    for ax, pick in zip(axes.flat, picks):
        possession = possessions[pick]
        row = index.loc[possession.possession_id]
        draw_possession(ax, possession.trajectory)
        target = row["shot_target_direction"]
        if pd.isna(target):
            shot = "no shot"
        elif row["shot_seconds_after_start"] < rebound_window:
            shot = "rim at start only"
        else:
            shot = "shot ok" if target == row["attack_direction_source"] else "SHOT MISMATCH"
        ax.set_title(f"{possession.possession_id}  Q{row['quarter']}  T={possession.trajectory.shape[0]}  {shot}",
                     fontsize=7.5, color=INK)
        print(possession.possession_id, f"Q{row['quarter']}", f"T={possession.trajectory.shape[0]}",
              f"source_direction={row['attack_direction_source']}", shot)
    handles = [
        plt.Line2D([], [], color=OFFENSE_COLOR, lw=1.2, label="Offense (0-4)"),
        plt.Line2D([], [], color=DEFENSE_COLOR, lw=1.2, label="Defense (5-9)"),
        plt.Line2D([], [], color=INK, lw=1.5, label="Ball (10)"),
        plt.Line2D([], [], color=MUTED, marker="o", lw=0, ms=4, label="Start"),
        plt.Line2D([], [], color=INK, marker="X", lw=0, ms=6, label="Ball end"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"{args.n} random possessions, seed {args.seed}: offense should attack the right-hand rim",
                 fontsize=11, color=INK, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
