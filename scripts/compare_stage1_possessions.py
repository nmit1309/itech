"""Phase 3.4d: compare the new Stage 1 possessions with the JSON pipeline (measurement only).

For every game present in both, the pipeline runs are recomputed from the raw JSON
(segment_runs is deterministic, so run number == possession_id suffix) to recover
their timestamps, then matched to Stage 1 possessions by time overlap.
Nothing is written outside --out.

Usage:
  python scripts/compare_stage1_possessions.py --stage1 <possession_summary.csv> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data.possession import live_mask, process_game, segment_runs
from smartcoach.data.sportvu import parse_game

ROOT = Path(__file__).resolve().parents[1]


def interval_iou(a0, a1, b0, b1):
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    config = load_config(ROOT / "configs" / "possession.yaml")
    cfg = config["possession"]
    raw_dir = ROOT / config["extraction"]["out_dir"]
    index = pd.read_csv(ROOT / config["output"]["index"], dtype={"game_id": str})
    s1 = pd.read_csv(args.stage1, dtype={"game_id": str, "possession_id": str})
    games = sorted(set(s1.game_id) & set(index.game_id))
    print("games in both:", games, "| stage1 only:", sorted(set(s1.game_id) - set(index.game_id)))

    match_rows, game_rows = [], []
    for gid in games:
        frames = parse_game(raw_dir / f"{gid}.json")
        runs = segment_runs(frames, cfg)
        _, rows, _ = process_game(frames, cfg)
        ts = frames.timestamp_ms
        live = live_mask(frames, cfg)
        pipe = pd.DataFrame(rows)
        pipe["start_ts"] = [int(ts[r.start]) for r in runs]
        pipe["end_ts"] = [int(ts[r.end - 1]) for r in runs]
        idx_g = index[index.game_id == gid].reset_index(drop=True)
        same = (len(idx_g) == len(pipe)) and np.allclose(
            idx_g.game_clock_start.values, pipe.game_clock_start.values, equal_nan=True)
        usable = pipe[pipe.drop_reason.isna()].reset_index(drop=True)
        g1 = s1[s1.game_id == gid].reset_index(drop=True)

        # dead-ball share of each Stage 1 possession, judged by the pipeline live mask
        dead_share = []
        for _, p in g1.iterrows():
            m = (ts >= p.start_ts) & (ts <= p.end_ts)
            dead_share.append(float((~live[m]).mean()) if m.any() else np.nan)
        g1 = g1.assign(dead_share=dead_share)

        # pipeline frame completeness on unique frames vs Stage 1 valid frames
        game_rows.append({
            "game_id": gid, "index_reproduced": bool(same),
            "pipe_runs": len(pipe), "pipe_usable": len(usable), "stage1_possessions": len(g1),
            "pipe_complete_ratio_unique_frames": round(float(frames.complete.mean()), 4),
            "stage1_dead_share_median": round(float(np.nanmedian(dead_share)), 4),
            "stage1_dead_share_gt10pct": int((np.array(dead_share) > 0.10).sum()),
        })

        for _, p in g1.iterrows():
            best, best_iou = None, 0.0
            for j, q in usable.iterrows():
                if q.end_ts < p.start_ts or q.start_ts > p.end_ts:
                    continue
                iou = interval_iou(p.start_ts, p.end_ts, q.start_ts, q.end_ts)
                if iou > best_iou:
                    best, best_iou = j, iou
            row = {"game_id": gid, "s1_id": p.possession_id, "s1_start": p.start_ts, "s1_end": p.end_ts,
                   "s1_team": p.team_offense, "s1_conf": p.offense_confidence,
                   "s1_right": bool(p.attack_right), "s1_dead_share": p.dead_share, "iou": best_iou}
            if best is not None:
                q = usable.loc[best]
                row.update({"pipe_id": q.possession_id, "pipe_start": q.start_ts, "pipe_end": q.end_ts,
                            "pipe_team": q.offense_team, "pipe_dir": q.attack_direction_source})
            match_rows.append(row)

        # reverse direction: pipeline usable possessions covered by a Stage 1 possession
        cov = 0
        for _, q in usable.iterrows():
            ious = [interval_iou(p.start_ts, p.end_ts, q.start_ts, q.end_ts) for _, p in g1.iterrows()
                    if not (q.end_ts < p.start_ts or q.start_ts > p.end_ts)]
            cov += int(len(ious) > 0 and max(ious) >= args.iou)
        game_rows[-1]["pipe_usable_matched"] = cov
        del frames
        print(gid, game_rows[-1], flush=True)

    m = pd.DataFrame(match_rows)
    g = pd.DataFrame(game_rows)
    m.to_csv(args.out / "stage1_vs_pipeline_matches.csv", index=False)
    g.to_csv(args.out / "stage1_vs_pipeline_games.csv", index=False)

    ok = m[m.iou >= args.iou].copy()
    ok["d_start_s"] = (ok.s1_start - ok.pipe_start) / 1000
    ok["d_end_s"] = (ok.s1_end - ok.pipe_end) / 1000
    team_known = ok.pipe_team.notna()
    pipe_right = ok.pipe_dir.map({1: True, -1: False, 1.0: True, -1.0: False})

    # Stage 1 per-possession direction vs its own majority per (game, team, quarter)
    s1g = s1[s1.game_id.isin(games)].copy()
    maj = s1g.groupby(["game_id", "team_offense", "quarter"])["attack_right"].transform(lambda s: s.mean() > 0.5)
    summary = {
        "games": games,
        "iou_threshold": args.iou,
        "stage1_possessions": int(len(m)),
        "stage1_with_any_overlap": int(m.pipe_id.notna().sum()) if "pipe_id" in m else 0,
        "stage1_matched": int(len(ok)),
        "stage1_match_rate": round(len(ok) / len(m), 4),
        "pipe_usable": int(g.pipe_usable.sum()),
        "pipe_usable_matched": int(g.pipe_usable_matched.sum()),
        "pipe_match_rate": round(g.pipe_usable_matched.sum() / g.pipe_usable.sum(), 4),
        "iou_median_matched": round(float(ok.iou.median()), 4),
        "abs_d_start_median_s": round(float(ok.d_start_s.abs().median()), 3),
        "abs_d_end_median_s": round(float(ok.d_end_s.abs().median()), 3),
        "d_start_median_s_signed": round(float(ok.d_start_s.median()), 3),
        "d_end_median_s_signed": round(float(ok.d_end_s.median()), 3),
        "team_agree": round(float((ok.s1_team[team_known] == ok.pipe_team[team_known].astype("int64")).mean()), 4),
        "team_n": int(team_known.sum()),
        "direction_agree": round(float((ok.s1_right == pipe_right).mean()), 4),
        "direction_n": int(pipe_right.notna().sum()),
        "stage1_dir_vs_own_majority": round(float((s1g.attack_right == maj).mean()), 4),
        "stage1_dead_share_median": round(float(m.s1_dead_share.median()), 4),
        "stage1_dead_share_gt10pct_share": round(float((m.s1_dead_share > 0.10).mean()), 4),
        "unmatched_stage1_dead_share_median": round(float(m[m.iou < args.iou].s1_dead_share.median()), 4),
        "index_reproduced_all": bool(g.index_reproduced.all()),
    }
    (args.out / "stage1_vs_pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(g.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
