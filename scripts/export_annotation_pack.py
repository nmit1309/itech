"""
Export the hand annotation pack to data/real/annotation/ from usable possessions and weak labels.

Hand out images/, gifs/ and sheet_<annotator>.csv with docs/annotation_guide.md. Never hand out key.csv.
"""

import argparse
import pickle
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from smartcoach.config import load_config
from smartcoach.labeling.annotation import (
    annotation_sheet, annotator_sheet, assign_ids_and_annotators, key_table, select_sample,
)
from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT

ROOT = Path(__file__).resolve().parents[1]
OFFENSE_COLOR = "#2563EB"
DEFENSE_COLOR = "#E8590C"
BALL_COLOR = "#E6007E"
COURT_COLOR = "#8A9099"
ATTACK_HALF_COLOR = "#F2F4F7"
RIM_OFFSET_FT = 5.25
ARROW_EVERY_S = 1.0
GIF_PX_PER_FT = 7
GIF_MARGIN_PX = 12


def draw_court(ax) -> None:
    half = COURT_LENGTH_FT / 2
    ax.fill_between([half, COURT_LENGTH_FT], 0, COURT_WIDTH_FT, color=ATTACK_HALF_COLOR, zorder=0)
    ax.plot([0, COURT_LENGTH_FT, COURT_LENGTH_FT, 0, 0], [0, 0, COURT_WIDTH_FT, COURT_WIDTH_FT, 0], color=COURT_COLOR, lw=1)
    ax.plot([half, half], [0, COURT_WIDTH_FT], color=COURT_COLOR, lw=0.8)
    ax.plot(COURT_LENGTH_FT - RIM_OFFSET_FT, COURT_WIDTH_FT / 2, "o", mfc="none", mec="#1F2328", ms=8)
    ax.annotate("", xy=(COURT_LENGTH_FT - 16, COURT_WIDTH_FT + 3), xytext=(half + 4, COURT_WIDTH_FT + 3),
                arrowprops={"arrowstyle": "-|>", "color": "#1F2328"})
    ax.text(half + 5, COURT_WIDTH_FT + 4, "attack direction, rim on the right", fontsize=8, color="#1F2328")
    ax.set_xlim(-2, COURT_LENGTH_FT + 2)
    ax.set_ylim(-2, COURT_WIDTH_FT + 8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_path(ax, path: np.ndarray, color: str, every: int, lw: float, alpha: float) -> None:
    """A path with arrowheads along time, an open dot at the start and a cross at the end."""
    ax.plot(*path.T, color=color, lw=lw, alpha=alpha)
    steps = np.arange(every, len(path), every)
    if len(steps):
        ax.quiver(*path[steps - 1].T, *(path[steps] - path[steps - 1]).T, color=color, alpha=alpha,
                  angles="xy", scale_units="xy", scale=1, width=0.003, headwidth=5, headlength=6)
    ax.plot(*path[0], "o", mfc="white", mec=color, ms=5)
    ax.plot(*path[-1], "x", color=color, ms=6)


def render_png(trajectory: np.ndarray, annotation_id: str, path: Path, fps: float) -> None:
    every = max(1, int(ARROW_EVERY_S * fps))
    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=110)
    draw_court(ax)
    for player in range(5, 10):
        draw_path(ax, trajectory[:, player], DEFENSE_COLOR, every, 0.8, 0.65)
    for player in range(5):
        draw_path(ax, trajectory[:, player], OFFENSE_COLOR, every, 1.0, 0.85)
    draw_path(ax, trajectory[:, 10], BALL_COLOR, every, 2.2, 1.0)
    handles = [
        plt.Line2D([], [], color=OFFENSE_COLOR, lw=1.5, label="Offense"),
        plt.Line2D([], [], color=DEFENSE_COLOR, lw=1.5, label="Defense"),
        plt.Line2D([], [], color=BALL_COLOR, lw=2.5, label="Ball"),
        plt.Line2D([], [], color=COURT_COLOR, marker="o", mfc="white", lw=0, label="Start"),
        plt.Line2D([], [], color=COURT_COLOR, marker="x", lw=0, label="End"),
        plt.Line2D([], [], color=COURT_COLOR, marker=">", lw=0, label=f"Arrow every {ARROW_EVERY_S:.0f} s"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=6, frameon=False, fontsize=8)
    ax.set_title(f"id {annotation_id}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def render_gif(trajectory: np.ndarray, path: Path, fps: float) -> None:
    """Animation at fps, drawn directly with PIL. Holds no id, game or label."""
    scale, margin = GIF_PX_PER_FT, GIF_MARGIN_PX
    size = (COURT_LENGTH_FT * scale + 2 * margin, COURT_WIDTH_FT * scale + 2 * margin)

    def pixel(xy):
        return margin + xy[0] * scale, size[1] - margin - xy[1] * scale

    background = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(background)
    half = COURT_LENGTH_FT / 2
    draw.rectangle([pixel((half, COURT_WIDTH_FT)), pixel((COURT_LENGTH_FT, 0))], fill=ATTACK_HALF_COLOR)
    draw.rectangle([pixel((0, COURT_WIDTH_FT)), pixel((COURT_LENGTH_FT, 0))], outline=COURT_COLOR)
    draw.line([pixel((half, 0)), pixel((half, COURT_WIDTH_FT))], fill=COURT_COLOR)
    rim = pixel((COURT_LENGTH_FT - RIM_OFFSET_FT, COURT_WIDTH_FT / 2))
    draw.ellipse([rim[0] - 6, rim[1] - 6, rim[0] + 6, rim[1] + 6], outline="#1F2328", width=2)

    frames = []
    for t in range(len(trajectory)):
        frame = background.copy()
        canvas = ImageDraw.Draw(frame)
        canvas.line([pixel(p) for p in trajectory[:t + 1, 10]], fill=BALL_COLOR, width=2)
        for player in range(10):
            x, y = pixel(trajectory[t, player])
            color = OFFENSE_COLOR if player < 5 else DEFENSE_COLOR
            canvas.ellipse([x - 7, y - 7, x + 7, y + 7], fill=color)
        x, y = pixel(trajectory[t, 10])
        canvas.ellipse([x - 5, y - 5, x + 5, y + 5], fill=BALL_COLOR, outline="black")
        frames.append(frame.quantize(colors=32, dither=Image.Dither.NONE))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "labeling.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["annotation"]
    possession_cfg = load_config(ROOT / "configs" / "possession.yaml")

    with (ROOT / possession_cfg["output"]["possessions"]).open("rb") as f:
        by_id = {p.possession_id: p for p in pickle.load(f)}
    table = pd.read_csv(ROOT / config["output"]["labels"], dtype={"game_id": str}, encoding="utf-8")
    unknown = set(table["possession_id"]) ^ set(by_id)
    if unknown:
        raise ValueError(f"weak labels and usable possessions differ on {len(unknown)} ids; rerun run_weak_labeler.py")

    assigned = assign_ids_and_annotators(select_sample(table, cfg), cfg)

    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    images, gifs = out / "images", out / "gifs"
    for folder in (images, gifs):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()

    annotation_sheet(assigned, cfg["annotators"]).to_csv(out / "annotation_sheet.csv", index=False, encoding="utf-8")
    for name in cfg["annotators"]:
        annotator_sheet(assigned, name).to_csv(out / f"sheet_{name}.csv", index=False, encoding="utf-8")
    key_table(assigned).to_csv(out / "key.csv", index=False, encoding="utf-8")

    fps = config["fps"]
    t0 = time.perf_counter()
    for row in assigned.itertuples():
        render_png(by_id[row.possession_id].trajectory, row.id, images / f"{row.id}.png", fps)
    print(f"PNG: {len(assigned)} in {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    gif_count = 0
    for row in assigned.itertuples():
        if time.perf_counter() - t0 > cfg["gif_max_minutes"] * 60:
            shutil.rmtree(gifs)
            print(f"GIF stopped: over {cfg['gif_max_minutes']} minutes, removed the partial set")
            gif_count = 0
            break
        render_gif(by_id[row.possession_id].trajectory, gifs / f"{row.id}.gif", cfg["gif_fps"])
        gif_count += 1
    print(f"GIF: {gif_count} in {time.perf_counter() - t0:.1f} s")

    print("\n=== Sample (aggregates only) ===")
    print(f"possessions: {len(assigned)}; games: {assigned['game_id'].nunique()}; "
          f"per game min {assigned.groupby('game_id').size().min()} max {assigned.groupby('game_id').size().max()}")
    print("per T bin:", assigned["T_bin"].value_counts().sort_index().to_dict(),
          "all usable:", (np.digitize(table["T"], cfg["t_bin_edges"]) - 1).tolist().count(0), "in bin 0")
    print("weak label in sample:", assigned["label"].value_counts().to_dict())
    print("selection:", assigned["selection_reason"].value_counts().to_dict())
    print("assigned:", assigned["assigned_to"].value_counts().to_dict())


if __name__ == "__main__":
    main()
