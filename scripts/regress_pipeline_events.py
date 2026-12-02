"""
3d-0 (2a): regression test for recording eventIds in the possession pipeline.

  snapshot --src <path to a src/ dir> --out <dir> [--write-build <dir>]
      Runs the pipeline of that source tree on the 60 manifest games and writes snapshot.parquet: one row
      per run with possession_id, frame_start/frame_end (from segment_runs), quarter, clocks, duration,
      offense team, direction, drop reason, T, and for usable possessions sha256 of the trajectory, of
      ball_z and of the 21 handcrafted features. --write-build also saves the pickle, index and audit of
      that run (used for the new code only, to data/real/events_v1/, gitignored).

  compare <old_dir> <new_dir>
      Every field above must be identical for every run of every game (100%); exits 1 otherwise and
      lists the differences.

Old code: a `git worktree` of the commit before the change, passed with --src. The script imports
`smartcoach` from --src, so the same script measures both versions.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["possession_id", "game_id", "quarter", "frame_start", "frame_end", "game_clock_start", "game_clock_end",
          "duration_s", "offense_team", "attack_direction_source", "drop_reason", "T", "interp_ratio",
          "traj_sha256", "ball_z_sha256", "features_sha256", "player_ids"]


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def snapshot(src: Path, out: Path, build_dir: Path | None) -> None:
    sys.path.insert(0, str(src.resolve()))
    for m in [m for m in sys.modules if m.startswith("smartcoach")]:
        del sys.modules[m]
    sportvu = importlib.import_module("smartcoach.data.sportvu")
    pos = importlib.import_module("smartcoach.data.possession")
    cfgmod = importlib.import_module("smartcoach.config")
    hc = importlib.import_module("smartcoach.features.handcrafted")
    assert Path(pos.__file__).resolve().is_relative_to(src.resolve()), pos.__file__
    config = cfgmod.load_config(ROOT / "configs" / "possession.yaml")
    fcfg = cfgmod.load_config(ROOT / "configs" / "features.yaml")
    names, fps = fcfg["possession_features"], fcfg["fps"]
    cfg = config["possession"]
    games = pd.read_csv(ROOT / config["extraction"]["manifest"], dtype=str)
    paths = sorted(ROOT / config["extraction"]["out_dir"] / n for n in games["json_file"])
    out.mkdir(parents=True, exist_ok=False)
    rows, all_poss, all_idx, audits = [], [], [], []
    t_start = time.perf_counter()
    for k, path in enumerate(paths, 1):
        frames = sportvu.parse_game(path)
        runs = pos.segment_runs(frames, cfg)
        possessions, idx_rows, audit = pos.process_game(frames, cfg)
        if len(runs) != len(idx_rows):
            raise SystemExit(f"{path.stem}: {len(runs)} runs but {len(idx_rows)} index rows")
        by_id = {p.possession_id: p for p in possessions}
        for run, r in zip(runs, idx_rows):
            row = {f: r.get(f) for f in ("possession_id", "game_id", "quarter", "game_clock_start", "game_clock_end",
                                         "duration_s", "offense_team", "attack_direction_source", "drop_reason", "T",
                                         "interp_ratio")}
            row.update(frame_start=int(run.start), frame_end=int(run.end))
            p = by_id.get(r["possession_id"])
            if p is not None:
                row["traj_sha256"] = sha(np.asarray(p.trajectory, dtype=np.float32))
                row["ball_z_sha256"] = sha(np.asarray(p.meta["ball_z"], dtype=np.float32))
                row["features_sha256"] = sha(hc.possession_features(p.trajectory, names, fps=fps).astype(np.float64))
                row["player_ids"] = ",".join(map(str, p.meta["player_ids"]))
            rows.append(row)
        if build_dir is not None:
            all_poss.extend(possessions)
            all_idx.extend(idx_rows)
            audits.append(audit)
        del frames
        print(f"{k:2d}/{len(paths)} {path.stem} runs {len(runs)} usable {len(possessions)} "
              f"{time.perf_counter() - t_start:.0f} s", flush=True)
    snap = pd.DataFrame(rows)
    for f in FIELDS:
        if f not in snap:
            snap[f] = None
    snap[FIELDS].to_parquet(out / "snapshot.parquet", index=False)
    (out / "source.json").write_text(json.dumps({"src": str(src.resolve()), "possession_py": pos.__file__,
                                                 "n_games": len(paths), "n_runs": len(snap),
                                                 "n_usable": int(snap["traj_sha256"].notna().sum())}, indent=2),
                                     encoding="utf-8")
    if build_dir is not None:
        build_dir.mkdir(parents=True, exist_ok=False)
        with open(build_dir / "possessions_unlabeled.pkl", "wb") as f:
            pickle.dump(all_poss, f)
        idx = pd.DataFrame(all_idx)
        idx["offense_team"] = idx["offense_team"].astype("Int64")
        idx.to_csv(build_dir / "possessions_index.csv", index=False, encoding="utf-8")
        (build_dir / "audit.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(f"-> {out} ({len(snap)} runs, {snap['traj_sha256'].notna().sum()} usable)")


def compare(old_dir: Path, new_dir: Path) -> int:
    a = pd.read_parquet(old_dir / "snapshot.parquet")
    b = pd.read_parquet(new_dir / "snapshot.parquet")
    report = {"n_old": len(a), "n_new": len(b)}
    if len(a) != len(b) or (a["possession_id"].to_numpy() != b["possession_id"].to_numpy()).any():
        report["ids_identical"] = False
        print(json.dumps(report, indent=2))
        return 1
    diffs = {}
    for f in FIELDS:
        x, y = a[f].astype(object), b[f].astype(object)
        same = (x == y) | (x.isna() & y.isna())
        diffs[f] = int((~same).sum())
    report.update(ids_identical=True, n_usable=int(a["traj_sha256"].notna().sum()), mismatches_per_field=diffs,
                  identical_100pct=all(v == 0 for v in diffs.values()))
    print(json.dumps(report, indent=2))
    (new_dir / "compare_vs_old.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["identical_100pct"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("--src", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--write-build", default=None)
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    args = ap.parse_args()
    if args.cmd == "snapshot":
        snapshot(Path(args.src), Path(args.out), Path(args.write_build) if args.write_build else None)
        return 0
    return compare(Path(args.old), Path(args.new))


if __name__ == "__main__":
    sys.exit(main())
