"""
Phase 3.4a: read-only survey of the Stage 1 data in the parent directory.

Reads tracking_data_clean.csv in chunks, one event at a time, and never writes to the parent
directory. No model is trained here. Every label in the Stage 1 files comes from a rule, so all
of them are label_source=weak. Writes docs/data_survey.md and caches the slow scan in runs/.

Usage:
    python scripts/survey_real_data.py                # full run
    python scripts/survey_real_data.py --reuse-scan   # re-analyse the cached scan
"""
import argparse
import ctypes
import json
import pickle
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sps

from smartcoach.data.dataset import split_by_game
from smartcoach.features.handcrafted import possession_features
from smartcoach.schema import Possession

REPO_ROOT = Path(__file__).resolve().parents[1]
PARENT = REPO_ROOT.parent
CACHE_DIR = REPO_ROOT / "runs" / "data_survey"
REPORT_PATH = REPO_ROOT / "docs" / "data_survey.md"
RAW_ARCHIVES = PARENT / "NBA-Player-Movements-master" / "data" / "2016.NBA.Raw.SportVU.Game.Logs"
RAW_JSON_SAMPLE = PARENT / "data_extracted" / "0021500001.json"
RAW_GAME_ID = 21500001

CHUNK_ROWS = 2_000_000
COURT_X, COURT_Y = 94.0, 50.0
FPS_RAW, FPS_TARGET = 25, 5
BIN_MS = 1000 // FPS_TARGET
HOLD_FT, HOLD_Z_FT = 3.0, 9.0
SHOT_Z_FT = 10.0  # rim height; a ball above it is taken as a shot or lob
SAMPLE_SIZE, SEED = 20, 42
CLASSES = ["fast_break", "pick_and_roll", "isolation", "motion_offense"]
RULE_INPUTS = [
    "duration_sec", "ball_speed_early", "ball_speed_mid", "ball_speed_late", "avg_speed",
    "avg_spacing", "avg_variance", "ball_x_mean", "n_players_paint",
]
# Rule inputs that depend on which team is called the offense
TEAM_DEPENDENT = ["avg_spacing", "avg_variance", "n_players_paint"]
RHO_OVERLAP = 0.5


def peak_rss_mb() -> Optional[float]:
    """Peak working set of this process; psutil is not a project dependency."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    kernel32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize / 2**20


def describe(values: Any) -> Dict[str, float]:
    a = pd.Series(values, dtype="float64").dropna().to_numpy()
    if a.size == 0:
        return {"count": 0}
    p = np.percentile(a, [5, 25, 50, 75, 95])
    return {
        "count": int(a.size), "mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
        "p5": float(p[0]), "p25": float(p[1]), "p50": float(p[2]), "p75": float(p[3]),
        "p95": float(p[4]), "max": float(a.max()),
    }


def hist_percentiles(hist: np.ndarray, edges: np.ndarray) -> Dict[str, float]:
    cum = np.cumsum(hist) / max(hist.sum(), 1)
    return {f"p{q}": float(edges[np.searchsorted(cum, q / 100) + 1]) for q in (1, 50, 99)}


def stage1_rule_inputs(ts, team, pid, x, y, offense_team) -> Dict[str, float]:
    """Same calculations as cells 17-18 of the Stage 1 notebook, in faster form."""
    is_ball = pid == -1
    out: Dict[str, float] = {}

    p_order = np.lexsort((ts[~is_ball], pid[~is_ball]))
    p_pid = pid[~is_ball][p_order]
    px, py = x[~is_ball][p_order], y[~is_ball][p_order]
    same = p_pid[1:] == p_pid[:-1]
    step = np.hypot(np.diff(px), np.diff(py))
    speeds = pd.Series(step[same]).groupby(p_pid[1:][same]).mean()
    out["avg_speed"] = float(speeds.mean()) if len(speeds) else 0.0

    off = team == offense_team
    o_ts, ox, oy, o_pid = ts[off], x[off], y[off], pid[off]
    _, first = np.unique(o_ts, return_index=True)
    first_ts = o_ts[np.sort(first)][:50]
    spacings = []
    for moment in first_ts:
        coords = np.column_stack((ox[o_ts == moment], oy[o_ts == moment]))
        if len(coords) >= 2:
            i, j = np.triu_indices(len(coords), 1)
            spacings.append(np.hypot(*(coords[i] - coords[j]).T).mean())
    out["avg_spacing"] = float(np.mean(spacings)) if spacings else 0.0

    b_order = np.argsort(ts[is_ball], kind="stable")
    b_ts, bx = ts[is_ball][b_order], x[is_ball][b_order]
    by = y[is_ball][b_order]
    out["ball_x_mean"] = float(bx.mean()) if bx.size else 0.0

    out["n_players_paint"] = float(((ox > 75) | (ox < 19)).sum() / max(ox.size, 1))
    spread = pd.DataFrame({"pid": o_pid, "x": ox, "y": oy}).groupby("pid").std()
    out["avg_variance"] = float((spread["x"].mean() + spread["y"].mean()) / 2)

    # Sequence rows exist where the ball is present and the offense has at least 2 players
    o_counts = pd.Series(o_ts).value_counts()
    keep = np.array([o_counts.get(t, 0) >= 2 for t in b_ts], dtype=bool) if b_ts.size else np.zeros(0, bool)
    sx, sy = bx[keep], by[keep]
    thirds = np.array_split(np.arange(sx.size), 3)
    for name, idx in zip(("early", "mid", "late"), thirds):
        if len(idx) < 2:
            out[f"ball_speed_{name}"] = 0.0
        else:
            out[f"ball_speed_{name}"] = float(np.hypot(np.diff(sx[idx]), np.diff(sy[idx])).mean())
    out["n_frames_raw"] = int(sx.size)
    return out


def apply_rule(df: pd.DataFrame) -> pd.DataFrame:
    """suggest_tactic from cell 19, vectorised. Thresholds are quantiles over the whole dataset."""
    s = pd.DataFrame(index=df.index)
    s["score_fast_break"] = (
        2 * ((df.duration_sec < 6) & (df.ball_speed_early > df.ball_speed_mid)).astype(int)
        + (df.avg_speed > df.avg_speed.quantile(0.75)).astype(int)
    )
    s["score_pick_and_roll"] = (
        (df.ball_speed_late > df.ball_speed_early).astype(int)
        + ((df.ball_x_mean > 40) & (df.ball_x_mean < 60)).astype(int)
        + (df.n_players_paint < 0.3).astype(int)
    )
    s["score_isolation"] = (
        (df.avg_spacing > df.avg_spacing.quantile(0.7)).astype(int)
        + 2 * (df.avg_variance < df.avg_variance.quantile(0.3)).astype(int)
    )
    s["score_motion_offense"] = (
        2 * (df.avg_variance > df.avg_variance.quantile(0.6)).astype(int)
        + (df.duration_sec > df.duration_sec.quantile(0.6)).astype(int)
    )
    # Column order is the notebook's dict order, which decides ties
    scores = s[[f"score_{c}" for c in CLASSES]].to_numpy()
    s["suggested_tactic"] = np.array(CLASSES)[scores.argmax(axis=1)]
    return s


class EventScan:
    """Accumulates everything that needs the raw rows, one event at a time."""

    def __init__(self, summary: pd.DataFrame, feature_names: List[str]):
        self.feature_names = feature_names
        self.meta = {(r.game_id, r.event_id): r for r in summary.itertuples(index=False)}
        self.events: List[Dict[str, Any]] = []
        self.keys_seen: set = set()
        self.non_contiguous = 0
        self.dt_event: Counter = Counter()
        self.frames_per_game: Dict[int, pd.DataFrame] = {}
        self.pending: List[pd.DataFrame] = []
        self.current_game: Optional[int] = None
        self.conflicts = 0
        self.frame_shape: Counter = Counter()
        self.event_ts: Dict[Any, np.ndarray] = {}
        self.first_ball: Dict[Any, np.ndarray] = {}
        self.samples: set = set()

    def flush_game(self) -> None:
        if not self.pending:
            return
        frames = pd.concat(self.pending, ignore_index=True)
        self.pending = []
        # The same timestamp must carry the same ball position in every event that holds it
        spread = frames.groupby("ts")["bx"].agg(["min", "max"])
        self.conflicts += int(((spread["max"] - spread["min"]) > 1e-6).sum())
        unique = frames.sort_values("ts", kind="stable").drop_duplicates("ts").reset_index(drop=True)
        self.frames_per_game[self.current_game] = unique

    def process(self, g: int, e: int, c: Dict[str, np.ndarray]) -> None:
        key = (g, e)
        if key in self.keys_seen:
            self.non_contiguous += 1
        self.keys_seen.add(key)
        if g != self.current_game:
            self.flush_game()
            self.current_game = g

        ts, team, pid = c["timestamp"], c["team_id"], c["player_id"]
        x, y, z = c["x"], c["y"], c["z"]
        uts, first, inv = np.unique(ts, return_index=True, return_inverse=True)
        n_frames = uts.size
        is_ball = pid == -1
        n_ball = np.bincount(inv[is_ball], minlength=n_frames)
        n_players = np.bincount(inv[~is_ball], minlength=n_frames)
        teams = np.unique(team[~is_ball])
        complete = (n_ball == 1) & (n_players == 10)
        if teams.size == 2:
            complete &= np.bincount(inv[team == teams[0]], minlength=n_frames) == 5
        else:
            complete[:] = False
        self.frame_shape.update(zip(n_ball.tolist(), n_players.tolist()))
        dup_rows = ts.size - np.unique(np.column_stack((ts, pid)), axis=0).shape[0]
        for gap, count in zip(*np.unique(np.diff(uts), return_counts=True)):
            self.dt_event[int(gap)] += int(count)

        bx, by, bz = (np.full(n_frames, np.nan) for _ in range(3))
        bx[inv[is_ball]], by[inv[is_ball]], bz[inv[is_ball]] = x[is_ball], y[is_ball], z[is_ball]
        real_shot = c["game_clock"][first]  # the Stage 1 clock columns are swapped in this file
        real_game = c["shot_clock"][first]
        near_team = np.full(n_frames, -1, dtype=np.int64)
        near_dist = np.full(n_frames, np.nan)

        row: Dict[str, Any] = {
            "game_id": g, "event_id": e, "quarter": int(c["quarter"][0]), "n_rows": int(ts.size),
            "n_frames": int(n_frames), "n_complete": int(complete.sum()), "dup_rows": int(dup_rows),
            "n_teams": int(teams.size),
        }
        valid_shot = real_shot[real_shot <= 24.0]
        row["n_clock_resets"] = int((np.diff(valid_shot) > 0.5).sum())
        row["pct_clock_fake"] = float((real_shot > 24.0).mean())
        row["first_ts"], row["last_ts"] = int(uts[0]), int(uts[-1])

        tensor = None
        if complete.any():
            keep = complete[inv]
            order = np.lexsort((pid[keep], team[keep], inv[keep]))
            fx = x[keep][order].reshape(-1, 11)
            fy = y[keep][order].reshape(-1, 11)
            fz = z[keep][order].reshape(-1, 11)
            fteam = team[keep][order].reshape(-1, 11)
            fpid = pid[keep][order].reshape(-1, 11)
            fts = uts[complete]
            dist = np.hypot(fx[:, 1:] - fx[:, :1], fy[:, 1:] - fy[:, :1])
            nearest = dist.argmin(axis=1)
            rows = np.arange(len(fx))
            nd = dist[rows, nearest]
            nt = fteam[rows, nearest + 1]
            near_team[complete], near_dist[complete] = nt, nd

            held = (nd <= HOLD_FT) & (fz[:, 0] < HOLD_Z_FT)
            votes = nt[held] if held.sum() >= 10 else nt
            vals, counts = np.unique(votes, return_counts=True)
            holder_team = int(vals[counts.argmax()])
            row["holder_team"] = holder_team
            row["holder_conf"] = float(counts.max() / counts.sum())
            row["holder_frames"] = int(held.sum())
            row["attack_right_ball"] = bool(np.median(fx[len(fx) // 2:, 0]) > COURT_X / 2)
            shots = np.flatnonzero(fz[:, 0] >= SHOT_Z_FT)
            row["attack_right_shot"] = bool(fx[shots[-1], 0] > COURT_X / 2) if shots.size else None

            grid = (fts - fts[0]) // BIN_MS
            down = np.unique(grid, return_index=True)[1]
            row["T5"] = int(down.size)
            row["T5_full"] = int((uts[-1] - uts[0]) // BIN_MS + 1)
            row["max_gap_ms"] = int(np.diff(fts).max()) if fts.size > 1 else 0
            unique_players = [np.unique(fpid[fteam == t]).size for t in teams]
            row["max_team_players"] = int(max(unique_players))
            is_off = fteam[0] == holder_team
            xy = np.stack((fx, fy), axis=-1)[down]
            tensor = np.concatenate((xy[:, is_off], xy[:, (~is_off) & (fpid[0] != -1)], xy[:, ~(fpid[0] != -1)]), axis=1)
            row["tensor_ok"] = bool(tensor.shape[1:] == (11, 2))
            if tensor.shape[0] >= 2 and row["tensor_ok"]:
                feats = possession_features(tensor, self.feature_names, fps=FPS_TARGET)
                row.update({f"feat_{n}": float(v) for n, v in zip(self.feature_names, feats)})

        self.pending.append(pd.DataFrame({
            "ts": uts, "q": c["quarter"][first], "game_clock": real_game, "shot_clock": real_shot,
            "bx": bx, "by": by, "bz": bz, "complete": complete, "near_team": near_team,
            "near_dist": near_dist,
        }))

        poss = self.meta.get(key)
        if poss is not None:
            self.event_ts[key] = uts
            self.first_ball[key] = np.array([bx[0], by[0], bz[0]])
            row["in_summary"] = True
            for prefix, off_team in (("mode", int(poss.team_offense)), ("holder", row.get("holder_team"))):
                if off_team is None:
                    continue
                inputs = stage1_rule_inputs(ts, team, pid, x, y, off_team)
                row.update({f"{prefix}_{k}": v for k, v in inputs.items()})
            if key in self.samples and tensor is not None:
                Possession(possession_id=f"{g}_{e}", game_id=str(g), trajectory=tensor, label_source="weak")
                row["schema_ok"] = True
        self.events.append(row)


def scan_tracking(path: Path, summary: pd.DataFrame, samples: set, feature_names: List[str]) -> Dict[str, Any]:
    scan = EventScan(summary, feature_names)
    scan.samples = samples
    inferred = pd.read_csv(path, nrows=100_000)
    header_game_id = pd.read_csv(path, nrows=1, dtype=str)["game_id"].iloc[0]
    columns = list(inferred.columns)
    nan_counts = pd.Series(0, index=columns, dtype="int64")
    n_rows = 0
    xy_edges = {"x": np.arange(-1, 96), "y": np.arange(-1, 52), "z": np.arange(-1, 41)}
    hists = {f"{kind}_{axis}": np.zeros(xy_edges[axis].size - 1, dtype=np.int64)
             for kind in ("ball", "player") for axis in xy_edges}
    extremes = {f"{kind}_{axis}": [np.inf, -np.inf] for kind in ("ball", "player") for axis in xy_edges}
    ball_mismatch = player_z_nonzero = n_ball_rows = 0
    clock_range = {c: [np.inf, -np.inf] for c in ("shot_clock", "game_clock")}
    rows_720 = 0
    games: set = set()

    read_seconds = 0.0
    started = time.perf_counter()
    reader = pd.read_csv(path, chunksize=CHUNK_ROWS)
    carry = None
    n_chunks = 0
    while True:
        tick = time.perf_counter()
        chunk = next(reader, None)
        read_seconds += time.perf_counter() - tick
        if chunk is None:
            break
        n_chunks += 1
        n_rows += len(chunk)
        nan_counts += chunk.isna().sum()
        games.update(chunk["game_id"].unique().tolist())
        is_ball = (chunk["player_id"] == -1).to_numpy()
        n_ball_rows += int(is_ball.sum())
        ball_mismatch += int((is_ball != (chunk["team_id"] == -1).to_numpy()).sum())
        player_z_nonzero += int((chunk["z"].to_numpy()[~is_ball] != 0).sum())
        rows_720 += int((chunk["game_clock"] == 720.0).sum())
        for name in clock_range:
            clock_range[name][0] = min(clock_range[name][0], float(chunk[name].min()))
            clock_range[name][1] = max(clock_range[name][1], float(chunk[name].max()))
        for axis, edges in xy_edges.items():
            values = chunk[axis].to_numpy()
            for kind, mask in (("ball", is_ball), ("player", ~is_ball)):
                selected = values[mask]
                hists[f"{kind}_{axis}"] += np.histogram(selected, bins=edges)[0]
                if selected.size:
                    bounds = extremes[f"{kind}_{axis}"]
                    bounds[0] = min(bounds[0], float(selected.min()))
                    bounds[1] = max(bounds[1], float(selected.max()))

        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        g = chunk["game_id"].to_numpy()
        e = chunk["event_id"].to_numpy()
        cuts = np.flatnonzero((g[1:] != g[:-1]) | (e[1:] != e[:-1])) + 1
        starts = np.r_[0, cuts]
        ends = np.r_[cuts, len(chunk)]
        arrays = {c: chunk[c].to_numpy() for c in columns}
        for s, t in zip(starts[:-1], ends[:-1]):
            scan.process(int(g[s]), int(e[s]), {c: a[s:t] for c, a in arrays.items()})
        carry = chunk.iloc[starts[-1]:].copy()
    if carry is not None and len(carry):
        arrays = {c: carry[c].to_numpy() for c in columns}
        scan.process(int(arrays["game_id"][0]), int(arrays["event_id"][0]), arrays)
    scan.flush_game()

    return {
        "file_size_gb": path.stat().st_size / 2**30,
        "columns": columns,
        "dtypes": {c: str(t) for c, t in inferred.dtypes.items()},
        "first_game_id_as_text": header_game_id,
        "n_rows": n_rows, "n_chunks": n_chunks, "chunk_rows": CHUNK_ROWS,
        "n_games": len(games), "games": sorted(games),
        "nan_counts": {k: int(v) for k, v in nan_counts.items()},
        "read_seconds": read_seconds, "scan_seconds": time.perf_counter() - started,
        "n_ball_rows": n_ball_rows, "ball_team_mismatch": ball_mismatch,
        "player_z_nonzero": player_z_nonzero, "rows_720": rows_720, "clock_range": clock_range,
        "hists": hists, "extremes": extremes, "edges": xy_edges,
        "events": scan.events, "dt_event": dict(scan.dt_event),
        "frame_shape": {f"{k[0]}b+{k[1]}p": v for k, v in scan.frame_shape.items()},
        "non_contiguous": scan.non_contiguous, "same_ts_ball_conflicts": scan.conflicts,
        "frames_per_game": scan.frames_per_game,
        "event_ts": scan.event_ts, "first_ball": scan.first_ball,
        "peak_rss_mb": peak_rss_mb(),
    }


def segment_possessions(frames: pd.DataFrame, game_id: int) -> List[Dict[str, Any]]:
    """Frame-level possessions, as designed in SmartCoach_Stage1_fixed.ipynb cells 6-7."""
    q, ts = frames["q"].to_numpy(), frames["ts"].to_numpy()
    sc = frames["shot_clock"].to_numpy(dtype=float).copy()
    sc[sc > 24.0] = np.nan  # 720 is the fillna value of Stage 1 cell 11, not a clock reading
    prev_valid = pd.Series(sc).ffill().shift(1).to_numpy()
    new = np.zeros(len(q), dtype=bool)
    new[0] = True
    new[1:] |= q[1:] != q[:-1]
    new[1:] |= (ts[1:] - ts[:-1]) > 500
    new[1:] |= (~np.isnan(sc[1:])) & (~np.isnan(prev_valid[1:])) & ((sc[1:] - prev_valid[1:]) > 0.5)
    seg = np.cumsum(new) - 1
    complete = frames["complete"].to_numpy()
    near_team, near_dist = frames["near_team"].to_numpy(), frames["near_dist"].to_numpy()
    bx, bz = frames["bx"].to_numpy(), frames["bz"].to_numpy()
    rows = []
    for idx in np.split(np.arange(len(q)), np.flatnonzero(new)[1:]):
        valid = ~np.isnan(sc[idx])
        clock_off = valid.mean() < 0.5
        if not clock_off:
            running = np.flatnonzero(valid & (sc[idx] < 23.99))
            if running.size == 0:
                continue
            idx = idx[running[0]:]
        duration = len(idx) / FPS_RAW
        if duration < 2.0 or duration > 24.5:
            continue
        ok = idx[complete[idx]]
        if ok.size == 0:
            continue
        held = (near_dist[ok] <= HOLD_FT) & (bz[ok] < HOLD_Z_FT)
        votes = near_team[ok][held] if held.sum() >= 10 else near_team[ok]
        vals, counts = np.unique(votes, return_counts=True)
        rows.append({
            "game_id": game_id, "quarter": int(q[idx[0]]), "duration": duration,
            "T5": len(idx) // (FPS_RAW // FPS_TARGET), "complete_ratio": float(complete[idx].mean()),
            "clock_off": bool(clock_off), "team": int(vals[counts.argmax()]),
            "conf": float(counts.max() / counts.sum()),
            "attack_right": bool(np.median(bx[ok[len(ok) // 2:]]) > COURT_X / 2),
            "stalled_ratio": float((np.diff(sc[idx]) == 0).mean()) if len(idx) > 1 else 0.0,
        })
    return rows


def direction_consistency(df: pd.DataFrame, column: str = "attack_right") -> Dict[str, Any]:
    """A team must attack one basket per half and switch at halftime; regulation only."""
    h = df[df["quarter"] <= 4].copy()
    h["half"] = np.where(h["quarter"] <= 2, "H1", "H2")
    h = h.dropna(subset=[column])
    h[column] = h[column].astype(bool)
    grouped = h.groupby(["game_id", "team", "half"])[column]
    majority = grouped.transform(lambda s: s.mean() > 0.5)
    table = grouped.mean().unstack()
    flips = (table["H1"] > 0.5) != (table["H2"] > 0.5)
    sides = (table > 0.5).reset_index().melt(id_vars=["game_id", "team"], value_name="right")
    opposite = sides.groupby(["game_id", "half"])["right"].nunique().eq(2)
    return {
        "n": int(len(h)),
        "agree_with_half_majority": float((h[column] == majority).mean()),
        "team_game_flip_at_halftime": float(flips.mean()),
        "team_game_pairs": int(len(flips)),
        "opponents_opposite_pct": 100 * float(opposite.mean()),
        "game_half_pairs": int(len(opposite)),
    }


def eta_squared(values: pd.Series, labels: pd.Series) -> float:
    data = pd.DataFrame({"v": values, "l": labels}).dropna()
    grand = data["v"].mean()
    between = data.groupby("l")["v"].apply(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
    total = ((data["v"] - grand) ** 2).sum()
    return float(between / total) if total else 0.0


def association(values: pd.Series, labels: pd.Series) -> Dict[str, Any]:
    data = pd.DataFrame({"v": values, "l": labels}).dropna()
    groups = [g["v"].to_numpy() for _, g in data.groupby("l")]
    return {
        "eta2": eta_squared(data["v"], data["l"]),
        "kruskal_p": float(sps.kruskal(*groups).pvalue),
        "median_by_class": {str(k): float(v) for k, v in data.groupby("l")["v"].median().items()},
    }


def analyse_raw_json(path: Path) -> Dict[str, Any]:
    started = time.perf_counter()
    game = json.loads(path.read_text(encoding="utf-8"))
    parse_seconds = time.perf_counter() - started
    moments = unique = eleven = null_shot = bad_player_xy = coords = no_coords = 0
    seen = set()
    for event in game["events"]:
        for m in event["moments"]:
            moments += 1
            if (m[0], m[1]) in seen:
                continue
            seen.add((m[0], m[1]))
            unique += 1
            null_shot += m[3] is None
            if not m[5]:
                no_coords += 1
                continue
            eleven += len(m[5]) == 11
            for row in m[5]:
                coords += 1
                bad_player_xy += not (0 <= row[2] <= COURT_X and 0 <= row[3] <= COURT_Y)
    return {
        "file": path.name, "size_mb": path.stat().st_size / 2**20, "parse_seconds": parse_seconds,
        "n_events": len(game["events"]), "moments": moments, "unique_frames": unique,
        "frames_with_11": eleven, "frames_no_coords": no_coords, "null_shot_clock_frames": null_shot,
        "coords": coords, "coords_out_of_court": bad_player_xy,
    }


def analyse_archives() -> Dict[str, Any]:
    files = sorted(RAW_ARCHIVES.glob("*.7z"))
    sizes = np.array([f.stat().st_size for f in files], dtype=float) / 2**20
    teams = Counter()
    odd_names = []
    for f in files:
        if f.name.startswith(RAW_ARCHIVES.name):
            odd_names.append(f.name)
        match = re.fullmatch(r"\d\d\.\d\d\.\d{4}\.(\w+)\.at\.(\w+)\.7z", f.name.replace(RAW_ARCHIVES.name, ""))
        if match:
            teams.update(match.groups())
    return {
        "n_files": len(files), "total_gb": float(sizes.sum() / 1024),
        "size_mb": describe(sizes), "n_under_1mb": int((sizes < 1).sum()), "n_teams": len(teams),
        "n_odd_names": len(odd_names), "odd_name_examples": odd_names[:3],
        "n_unique_games": len({f.name.replace(RAW_ARCHIVES.name, "") for f in files}),
        "smallest": [(f.name, f.stat().st_size) for f in sorted(files, key=lambda f: f.stat().st_size)[:5]],
    }


def split_report(table: pd.DataFrame, team_of_game: Dict[int, set]) -> Dict[str, Any]:
    """Runs the project's real split_by_game on one stub per game."""
    stubs = [SimpleNamespace(game_id=str(g)) for g in sorted(table["game_id"].unique())]
    out: Dict[str, Any] = {}
    mins = []
    for seed in [*range(20), SEED]:
        parts = split_by_game(stubs, seed=seed)
        ids = [[int(s.game_id) for s in part] for part in parts]
        counts = [table[table["game_id"].isin(i)]["suggested_tactic"].value_counts() for i in ids]
        test_min = int(counts[2].reindex(CLASSES).fillna(0).min())
        val_min = int(counts[1].reindex(CLASSES).fillna(0).min())
        if seed < 20:
            mins.append((val_min, test_min))
        if seed == SEED:
            train_teams = set().union(*(team_of_game[g] for g in ids[0]))
            eval_teams = set().union(*(team_of_game[g] for g in ids[1] + ids[2]))
            out["seed42"] = {
                "games": {n: i for n, i in zip(("train", "val", "test"), ids)},
                "possessions": [int(c.sum()) for c in counts],
                "class_counts": {n: {k: int(c.get(k, 0)) for k in CLASSES}
                                 for n, c in zip(("train", "val", "test"), counts)},
                "eval_teams": len(eval_teams),
                "eval_teams_in_train": len(eval_teams & train_teams),
            }
    out["n_games_per_split"] = [len(p) for p in split_by_game(stubs, seed=SEED)]
    out["val_min_class_over_20_seeds"] = describe([m[0] for m in mins])
    out["test_min_class_over_20_seeds"] = describe([m[1] for m in mins])
    return out


def analyse(scan: Dict[str, Any], summary: pd.DataFrame, tactics: pd.DataFrame,
            sample_keys: List[Any], feature_names: List[str]) -> Dict[str, Any]:
    m: Dict[str, Any] = {}
    ev = pd.DataFrame(scan["events"])
    ev["in_summary"] = ev["in_summary"].eq(True)

    # 1. tracking
    n_frames_event = int(ev["n_frames"].sum())
    frames = pd.concat(scan["frames_per_game"].values(), ignore_index=True)
    frames["game_id"] = np.repeat(list(scan["frames_per_game"]), [len(f) for f in scan["frames_per_game"].values()])
    dt_unique = Counter()
    for f in scan["frames_per_game"].values():
        same_q = f["q"].to_numpy()[1:] == f["q"].to_numpy()[:-1]
        gaps, counts = np.unique(np.diff(f["ts"].to_numpy())[same_q], return_counts=True)
        dt_unique.update({int(a): int(b) for a, b in zip(gaps, counts)})
    total_dt = sum(dt_unique.values())
    bins = {"<=35": lambda d: d <= 35, "36-44": lambda d: 36 <= d <= 44, "45-80": lambda d: 45 <= d <= 80,
            "81-500": lambda d: 81 <= d <= 500, ">500": lambda d: d > 500}
    gaps_arr = np.array(list(dt_unique), dtype=float)
    weights = np.array(list(dt_unique.values()), dtype=float)
    in_band = gaps_arr[(gaps_arr >= 36) & (gaps_arr <= 44)]
    band_w = weights[(gaps_arr >= 36) & (gaps_arr <= 44)]
    m["tracking"] = {
        **{k: scan[k] for k in ("file_size_gb", "columns", "dtypes", "first_game_id_as_text", "n_rows",
                                "n_chunks", "chunk_rows", "n_games", "games", "nan_counts", "read_seconds",
                                "scan_seconds", "n_ball_rows", "ball_team_mismatch", "player_z_nonzero",
                                "rows_720", "clock_range", "non_contiguous", "same_ts_ball_conflicts",
                                "peak_rss_mb")},
        "n_events": int(len(ev)),
        "events_per_game": ev.groupby("game_id").size().astype(int).to_dict(),
        "frames_event_level": n_frames_event,
        "frames_unique": int(len(frames)),
        "frame_repeat_factor": n_frames_event / len(frames),
        "rows_if_deduped": int(len(frames) * 11),
        "dup_rows_within_event": int(ev["dup_rows"].sum()),
        "unique_frames_per_game": {int(g): int(len(f)) for g, f in scan["frames_per_game"].items()},
        "dt_unique_top": dict(sorted(dt_unique.items(), key=lambda kv: -kv[1])[:8]),
        "dt_unique_bins": {k: sum(c for d, c in dt_unique.items() if fn(d)) / total_dt for k, fn in bins.items()},
        "dt_median_ms": float(pd.Series(np.repeat(gaps_arr, weights.astype(int))).median()),
        "fps_from_main_band": float(1000 / np.average(in_band, weights=band_w)) if in_band.size else None,
        "frame_shape_top": dict(sorted(scan["frame_shape"].items(), key=lambda kv: -kv[1])[:8]),
        "frames_complete_event_level": int(ev["n_complete"].sum()),
        "frames_complete_ratio_event_level": float(ev["n_complete"].sum() / n_frames_event),
        "frames_complete_ratio_unique": float(frames["complete"].mean()),
        "complete_ratio_first_game": float(scan["frames_per_game"][RAW_GAME_ID]["complete"].mean()),
        "events_with_any_missing": float((ev["n_complete"] < ev["n_frames"]).mean()),
        "n_teams_per_event": ev["n_teams"].value_counts().astype(int).to_dict(),
        "coords": {
            name: {
                "min": scan["extremes"][name][0], "max": scan["extremes"][name][1],
                **hist_percentiles(scan["hists"][name], scan["edges"][name.split("_")[1]]),
            } for name in scan["hists"]
        },
        "teams_per_game": None,
    }

    # possession_summary + keys
    tracking_keys = set(zip(ev["game_id"], ev["event_id"]))
    summary_keys = set(zip(summary["game_id"], summary["event_id"]))
    tactic_keys = set(zip(tactics["game_id"].astype(int), tactics["event_id"].astype(int)))
    value_cols = [c for c in summary.columns if c != "event_id"]
    dedup_mask = ~summary.sort_values("event_id").duplicated(subset=value_cols, keep="first").sort_index()
    span_mask_keys = ev[ev["in_summary"]].drop_duplicates(["game_id", "first_ts", "last_ts"])
    summary_ev = summary.merge(ev, on=["game_id", "event_id"], how="left", suffixes=("", "_ev"))
    dedup_keys = summary.loc[dedup_mask, ["game_id", "event_id"]].itertuples(index=False, name=None)
    dedup_total = union_total = 0
    per_game_ts: Dict[int, List[np.ndarray]] = defaultdict(list)
    for key in dedup_keys:
        arr = scan["event_ts"].get(tuple(int(v) for v in key))
        if arr is not None:
            dedup_total += arr.size
            per_game_ts[key[0]].append(arr)
    for arrays in per_game_ts.values():
        union_total += np.unique(np.concatenate(arrays)).size
    ratio = summary_ev["n_frames"] / FPS_RAW / summary_ev["duration_sec"]
    m["summary"] = {
        "columns": list(summary.columns), "n": int(len(summary)), "n_games": int(summary["game_id"].nunique()),
        "duration": describe(summary["duration_sec"]),
        "shot_clock_start": describe(summary["shot_clock_start"]),
        "shot_clock_end": describe(summary["shot_clock_end"]),
        "game_clock_start": describe(summary["game_clock_start"]),
        "quarter": summary["quarter"].value_counts().sort_index().astype(int).to_dict(),
        "per_game": summary.groupby("game_id").size().astype(int).to_dict(),
        "keys_in_tracking_pct": 100 * len(summary_keys & tracking_keys) / len(summary_keys),
        "tracking_in_summary_pct": 100 * len(summary_keys & tracking_keys) / len(tracking_keys),
        "tactic_in_summary_pct": 100 * len(tactic_keys & summary_keys) / len(tactic_keys),
        "dedup_by_values": int(dedup_mask.sum()),
        "dedup_by_time_span": int(len(span_mask_keys)),
        "frames_in_dedup_events": dedup_total,
        "frames_union_dedup_events": union_total,
        "frames_still_repeated_after_dedup_pct": 100 * (1 - union_total / dedup_total),
        "frames_over_duration_ratio": describe(ratio),
        "duration_off_by_over_25pct": float(((ratio - 1).abs() > 0.25).mean()),
        "events_with_clock_reset_pct": 100 * float((summary_ev["n_clock_resets"] > 0).mean()),
    }

    # 2. tensors
    samp = ev.set_index(["game_id", "event_id"]).loc[sample_keys].reset_index()
    samp["duration_sec"] = summary.set_index(["game_id", "event_id"]).loc[sample_keys]["duration_sec"].to_numpy()
    samp["team_offense"] = summary.set_index(["game_id", "event_id"]).loc[sample_keys]["team_offense"].to_numpy()
    in_sum = ev[ev["in_summary"]].copy()
    in_sum = in_sum.merge(summary[["game_id", "event_id", "team_offense", "duration_sec"]], on=["game_id", "event_id"])
    in_sum["team"] = in_sum["holder_team"]
    half_vote = direction_consistency(in_sum.rename(columns={"attack_right_ball": "attack_right"}))
    in_sum["half"] = np.where(in_sum["quarter"] <= 2, "H1", "H2")
    reg = in_sum[in_sum["quarter"] <= 4].dropna(subset=["attack_right_ball"]).copy()
    reg["attack_right_ball"] = reg["attack_right_ball"].astype(bool)
    reg["majority"] = reg.groupby(["game_id", "team", "half"])["attack_right_ball"].transform(lambda s: s.mean() > 0.5)
    shot_rows = reg.dropna(subset=["attack_right_shot"])
    samp = samp.merge(reg[["game_id", "event_id", "majority"]], on=["game_id", "event_id"], how="left")
    m["tensor"] = {
        "sample": samp[["game_id", "event_id", "quarter", "n_frames", "n_complete", "T5", "T5_full", "max_gap_ms",
                        "max_team_players", "n_clock_resets", "duration_sec", "holder_team", "team_offense",
                        "holder_conf", "attack_right_ball", "attack_right_shot", "majority",
                        "tensor_ok", "schema_ok"]].to_dict("records"),
        "sample_built": int(samp["tensor_ok"].eq(True).sum()),
        "sample_schema_ok": int(samp["schema_ok"].eq(True).sum()),
        "sample_missing_frames": int((samp["n_complete"] < samp["n_frames"]).sum()),
        "sample_T5": describe(samp["T5"]),
        "sample_substitution": int((samp["max_team_players"] > 5).sum()),
        "sample_gap_over_500ms": int((samp["max_gap_ms"] > 500).sum()),
        "sample_mode_agrees_holder": int((samp["holder_team"] == samp["team_offense"]).sum()),
        "all_T5": describe(in_sum["T5"]),
        "all_built": int(in_sum["tensor_ok"].eq(True).sum()),
        "all_n": int(len(in_sum)),
        "all_missing_frames_pct": 100 * float((in_sum["n_complete"] < in_sum["n_frames"]).mean()),
        "all_missing_frame_ratio": describe(1 - in_sum["n_complete"] / in_sum["n_frames"]),
        "all_substitution_pct": 100 * float((in_sum["max_team_players"] > 5).mean()),
        "all_gap_over_500ms_pct": 100 * float((in_sum["max_gap_ms"] > 500).mean()),
        "T5_over_300": int((in_sum["T5"] > 300).sum()),
        "T5_under_10": int((in_sum["T5"] < 10).sum()),
        "direction_events": half_vote,
        "direction_ball_vs_majority_pct": 100 * float((reg["attack_right_ball"] == reg["majority"]).mean()),
        "direction_shot_vs_majority_pct": 100 * float(
            (shot_rows["attack_right_shot"].astype(bool) == shot_rows["majority"]).mean()),
        "direction_shot_available_pct": 100 * float(len(shot_rows) / len(reg)),
    }

    # Frame-level possessions (what a rebuild could reach on these 9 games)
    segments: List[Dict[str, Any]] = []
    for game, f in scan["frames_per_game"].items():
        segments.extend(segment_possessions(f, game))
    seg = pd.DataFrame(segments)
    m["segments"] = {
        "n": int(len(seg)), "per_game": seg.groupby("game_id").size().astype(int).to_dict(),
        "duration": describe(seg["duration"]), "T5": describe(seg["T5"]),
        "complete_ratio": describe(seg["complete_ratio"]),
        "fully_complete_pct": 100 * float((seg["complete_ratio"] == 1).mean()),
        "offense_conf": describe(seg["conf"]), "conf_under_0_6": int((seg["conf"] < 0.6).sum()),
        "stalled_ratio": describe(seg["stalled_ratio"]),
        "clock_off": int(seg["clock_off"].sum()),
        "direction": direction_consistency(seg),
        "quarter": seg["quarter"].value_counts().sort_index().astype(int).to_dict(),
    }

    # 4. labels (label_source=weak)
    tac = tactics.copy()
    tac["game_id"] = tac["game_id"].astype(int)
    tac["event_id"] = tac["event_id"].astype(int)
    score_cols = [f"score_{c}" for c in CLASSES]
    scores = tac[score_cols].to_numpy()
    top = scores.max(axis=1)
    ties = (scores == top[:, None]).sum(axis=1)
    tac["tie"] = ties > 1
    ordered = np.sort(scores, axis=1)
    tac["margin"] = ordered[:, -1] - ordered[:, -2]
    joined = tac.merge(in_sum, on=["game_id", "event_id"], how="left")
    joined["all_inputs_ok"] = joined["mode_avg_speed"].notna()

    mode_inputs = joined[[f"mode_{c}" for c in RULE_INPUTS if c != "duration_sec"]].copy()
    mode_inputs.columns = [c[5:] for c in mode_inputs.columns]
    mode_inputs["duration_sec"] = joined["duration_sec"]
    repro = apply_rule(mode_inputs)
    holder_inputs = mode_inputs.copy()
    for col in TEAM_DEPENDENT:
        holder_inputs[col] = joined[f"holder_{col}"]
    repro_holder = apply_rule(holder_inputs)

    dedup_keys_df = summary.loc[dedup_mask, ["game_id", "event_id"]]
    tac_dedup = tac.merge(dedup_keys_df, on=["game_id", "event_id"])
    vc = tac["suggested_tactic"].value_counts()
    vc_dedup = tac_dedup["suggested_tactic"].value_counts()
    review = tac["needs_manual_review"].astype(bool)
    dup_groups = summary.merge(tac[["game_id", "event_id", "suggested_tactic"]], on=["game_id", "event_id"])
    label_consistency = dup_groups.groupby(value_cols)["suggested_tactic"].nunique()
    long_fast = joined[joined["suggested_tactic"] == "fast_break"]
    m["labels"] = {
        "label_source": "weak",
        "distribution": {k: int(v) for k, v in vc.items()},
        "distribution_pct": {k: 100 * float(v) / len(tac) for k, v in vc.items()},
        "imbalance_ratio": float(vc.max() / vc.min()),
        "distribution_dedup": {k: int(v) for k, v in vc_dedup.items()},
        "distribution_dedup_pct": {k: 100 * float(v) / len(tac_dedup) for k, v in vc_dedup.items()},
        "imbalance_ratio_dedup": float(vc_dedup.max() / vc_dedup.min()),
        "confidence": describe(tac["confidence"]),
        "confidence_top": {str(k): int(v) for k, v in tac["confidence"].value_counts().head(8).items()},
        "needs_review": int(review.sum()), "needs_review_pct": 100 * float(review.mean()),
        "needs_review_equals_conf_lt_0_4": float((review == (tac["confidence"] < 0.4)).mean()),
        "tie_pct": 100 * float(tac["tie"].mean()),
        "tie_pct_by_class": {k: 100 * float(v) for k, v in tac.groupby("suggested_tactic")["tie"].mean().items()},
        "margin_counts": {int(k): int(v) for k, v in tac["margin"].value_counts().sort_index().items()},
        "all_zero_scores": int((top == 0).sum()),
        "all_zero_labelled_fast_break": int(((top == 0) & (tac["suggested_tactic"] == "fast_break")).sum()),
        "fast_break_ties_won_by_order": int((tac["tie"] & (tac["suggested_tactic"] == "fast_break")).sum()),
        "repro_label_match_pct": 100 * float((repro["suggested_tactic"].values == joined["suggested_tactic"].values).mean()),
        "repro_scores_match_pct": {
            c: 100 * float((repro[c].values == joined[c].values).mean()) for c in score_cols
        },
        "repro_all_scores_match_pct": 100 * float(
            (repro[score_cols].values == joined[score_cols].values).all(axis=1).mean()),
        "rows_compared": int(len(joined)),
        "label_change_if_holder_team_pct": 100 * float(
            (repro_holder["suggested_tactic"].values != repro["suggested_tactic"].values).mean()),
        "mode_equals_min_team_pct": 100 * float(
            (in_sum["team_offense"] == in_sum.groupby("game_id")["team_offense"].transform("min")).mean()),
        "team_offense_values_per_game": {
            int(g): int(n) for g, n in summary.groupby("game_id")["team_offense"].nunique().items()},
        "mode_agrees_with_holder_pct": 100 * float((in_sum["team_offense"] == in_sum["holder_team"]).mean()),
        "holder_conf": describe(in_sum["holder_conf"]),
        "holder_conf_under_0_6": int((in_sum["holder_conf"] < 0.6).sum()),
        "dup_groups_with_conflicting_labels": int((label_consistency > 1).sum()),
        "dup_groups": int(len(label_consistency)),
        "fast_break_with_duration_ge_6": int((long_fast["duration_sec"] >= 6).sum()),
        "fast_break_total": int(len(long_fast)),
        "by_game": {
            int(g): {c: int(n) for c, n in part["suggested_tactic"].value_counts().items()}
            for g, part in tac_dedup.groupby("game_id")
        },
    }

    # 5. sequences_raw.pkl
    with open(PARENT / "sequences_raw.pkl", "rb") as f:
        sequences = pickle.load(f)
    keys = list(sequences)
    shapes = Counter(np.asarray(v).shape for v in sequences.values())
    pkl_keys = {(int(a), int(b)) for a, b in keys}
    first_err, centroid_err = [], []
    for key in pkl_keys & set(scan["first_ball"]):
        raw_key = (np.float64(key[0]), np.float64(key[1]))
        first_err.append(np.abs(sequences[raw_key][0, :3] - scan["first_ball"][key]).max())
    first_err_arr = np.array(first_err)
    all_arr = np.stack([sequences[k] for k in keys[:200]])
    raw_lengths = joined["mode_n_frames_raw"]
    m["sequences"] = {
        "type": type(sequences).__name__, "n": len(sequences), "shapes": {str(k): v for k, v in shapes.items()},
        "key_example": repr(keys[0]), "keys_in_summary_pct": 100 * len(pkl_keys & summary_keys) / len(pkl_keys),
        "first_row_equals_first_ball_pct": 100 * float((first_err_arr[~np.isnan(first_err_arr)] < 1e-4).mean()),
        "n_first_row_checked": int(first_err_arr.size),
        "col5_range_first_200": [float(all_arr[..., 5].min()), float(all_arr[..., 5].max())],
        "raw_lengths_stretched_to_50": describe(raw_lengths),
    }

    # 6. risks: which features repeat the rule's inputs, and how far length explains the labels
    feats = [f"feat_{n}" for n in feature_names if f"feat_{n}" in joined]
    overlap = {}
    for col in RULE_INPUTS:
        source = joined["duration_sec"] if col == "duration_sec" else joined[f"mode_{col}"]
        holder = source if col not in TEAM_DEPENDENT else joined[f"holder_{col}"]
        rows = []
        for f_col in feats:
            mask = source.notna() & joined[f_col].notna()
            rows.append({
                "feature": f_col[5:],
                "rho_stage1_team": float(sps.spearmanr(source[mask], joined.loc[mask, f_col]).statistic),
                "rho_holder_team": float(sps.spearmanr(holder[mask], joined.loc[mask, f_col]).statistic),
            })
        rows.sort(key=lambda r: -max(abs(r["rho_stage1_team"]), abs(r["rho_holder_team"])))
        overlap[col] = rows[:3]
    joined["T_raw_frames"] = joined["n_frames"]
    assoc = {
        "duration_sec": association(joined["duration_sec"], joined["suggested_tactic"]),
        "T5_event": association(joined["T5"], joined["suggested_tactic"]),
        "n_moments_frames": association(joined["T_raw_frames"], joined["suggested_tactic"]),
    }
    feature_eta = {f[5:]: eta_squared(joined[f], joined["suggested_tactic"]) for f in feats}
    corr_t = {
        f[5:]: float(sps.spearmanr(joined[f], joined["T5"], nan_policy="omit").statistic) for f in feats
    }
    team_of_game = {
        int(g): set(part["team_offense"].unique()) | set(part["holder_team"].dropna().astype(int).unique())
        for g, part in in_sum.groupby("game_id")
    }
    m["tracking"]["teams_per_game"] = {g: sorted(int(v) for v in s) for g, s in team_of_game.items()}
    m["risks"] = {
        "overlap": overlap,
        "association_with_label": assoc,
        "feature_eta2_top": dict(sorted(feature_eta.items(), key=lambda kv: -kv[1])[:8]),
        "feature_T_rho_top": dict(sorted(corr_t.items(), key=lambda kv: -abs(kv[1]))[:6]),
        "duration_T5_rho": float(sps.spearmanr(joined["duration_sec"], joined["T5"], nan_policy="omit").statistic),
        "split_all": split_report(tac, team_of_game),
        "split_dedup": split_report(tac_dedup, team_of_game),
    }
    return m


def stats_row(name: str, d: Dict[str, float], digits: int = 2) -> str:
    keys = ("mean", "std", "min", "p5", "p25", "p50", "p75", "p95", "max")
    return f"| {name} | {int(d['count'])} | " + " | ".join(f"{d[k]:.{digits}f}" for k in keys) + " |"


STATS_HEADER = "| Đại lượng | n | mean | std | min | p5 | p25 | p50 | p75 | p95 | max |\n|---|---|---|---|---|---|---|---|---|---|---|"


def render(m: Dict[str, Any]) -> str:
    """Builds the Vietnamese report. Every number comes from the metrics of this run."""
    t, s, ten, seg, lab, seq, risk, raw, arc = (
        m["tracking"], m["summary"], m["tensor"], m["segments"], m["labels"], m["sequences"], m["risks"],
        m["raw_json"], m["archives"],
    )
    n_rows = t["n_rows"]
    usable_archives = arc["n_files"] - arc["n_under_1mb"]
    possessions_per_game = seg["n"] / t["n_games"]
    est_possessions = possessions_per_game * usable_archives
    est_tensor_gb = est_possessions * seg["T5"]["mean"] * 11 * 2 * 4 / 2**30
    est_parse_min = raw["parse_seconds"] * usable_archives / 60
    raw_complete = raw["frames_with_11"] / raw["unique_frames"]
    dedup = risk["split_dedup"]
    seed42 = dedup["seed42"]
    team_games = Counter(team for teams in t["teams_per_game"].values() for team in teams)
    busiest = team_games.most_common(2)
    lines: List[str] = []
    add = lines.append

    add("# Phase 3.4a: Khảo sát dữ liệu thật\n")
    add(f"Sinh tự động bởi `scripts/survey_real_data.py` (commit gốc `{m['git_commit']}`). Dữ liệu thật SportVU 2015-16, "
        "thư mục cha chỉ đọc. Không huấn luyện model. **Mọi nhãn trong báo cáo này do luật sinh ra: `label_source=weak`, "
        "chưa kiểm tay.** Số trong file đều do script đo; câu ghi \"suy luận\" là diễn giải.\n")
    add("## Kết luận chính\n")
    add(f"1. **Luật gán nhãn đã tìm ra và đã kiểm chứng:** cell 19 của `[iTECH] _ CODE.ipynb`. Chạy lại luật từ tracking "
        f"khớp {lab['repro_label_match_pct']:.2f}% nhãn và {lab['repro_all_scores_match_pct']:.2f}% điểm trên {lab['rows_compared']} dòng.")
    add(f"2. **`event_id` không phải possession:** frame lặp trung bình {t['frame_repeat_factor']:.2f} lần giữa các event; "
        f"{s['events_with_clock_reset_pct']:.1f}% event có shot clock nhảy lên giữa chừng; {s['n']} dòng chỉ còn {s['dedup_by_values']} sau khử trùng, "
        f"và {s['frames_still_repeated_after_dedup_pct']:.1f}% frame vẫn lặp sau đó.")
    add(f"3. **`team_offense` không phải đội tấn công:** chỉ khớp đội giữ bóng ở {lab['mode_agrees_with_holder_pct']:.1f}% possession. "
        f"Tính lại bằng đội giữ bóng làm đổi {lab['label_change_if_holder_team_pct']:.1f}% nhãn. "
        "Đội giữ bóng là mốc suy ra, chưa đối chiếu play-by-play, và chưa rõ vì sao tỉ lệ khớp thấp hơn 50%; "
        "căn cứ chắc hơn là mã nguồn: `team_offense` lấy mode của `team_id` trên các dòng cầu thủ, mà mỗi đội có 5 dòng mỗi frame.")
    add(f"4. **Nhãn Stage 1 không nên dùng làm ground truth:** {lab['tie_pct']:.1f}% nhãn do hòa điểm và thứ tự trong dict quyết định; "
        f"{lab['fast_break_with_duration_ge_6']}/{lab['fast_break_total']} nhãn `fast_break` có duration từ 6 giây trở lên.")
    add(f"5. **9 trận là ít, nhưng trên đĩa có {arc['n_files']} file `.7z`** ({arc['total_gb']:.2f} GB). "
        f"Khuyến nghị dựng lại từ JSON gốc thay vì CSV: frame đủ 11 thực thể đạt {100 * raw_complete:.2f}% ở JSON so với "
        f"{100 * t['complete_ratio_first_game']:.2f}% ở CSV (cùng trận {RAW_GAME_ID}).\n")

    add("## 1. tracking_data_clean.csv\n")
    add(f"- Kích thước {t['file_size_gb']:.2f} GB; **{n_rows} dòng**; {t['n_chunks']} chunk, mỗi chunk {t['chunk_rows']} dòng.")
    add(f"- Thời gian: chỉ đọc chunk **{t['read_seconds']:.0f} s**; cả lượt quét và tính toán {t['scan_seconds']:.0f} s; RAM đỉnh {t['peak_rss_mb']:.0f} MB.")
    add(f"- **{t['n_games']} game**; **{t['n_events']} cặp (game_id, event_id)**. Event nằm liền nhau trong file (vi phạm: {t['non_contiguous']}).")
    add("\n| Cột | dtype | NaN |\n|---|---|---|")
    for c in t["columns"]:
        add(f"| {c} | {t['dtypes'][c]} | {t['nan_counts'][c]} |")
    add(f"\n`game_id` dạng chữ là `{t['first_game_id_as_text']}`, nhưng pandas suy ra int64 nên mất số 0 đầu; `tactic_suggestions.csv` và pkl lưu khóa dạng float.\n")
    add("**Tần suất lấy mẫu** (dt giữa frame duy nhất liền kề, cùng game và cùng hiệp):\n")
    add(f"- dt trung vị {t['dt_median_ms']:.0f} ms; fps tính trên nhóm 36-44 ms là **{t['fps_from_main_band']:.2f}**.")
    add("- Phân bố: " + ", ".join(f"{k} ms: {100 * v:.3f}%" for k, v in t["dt_unique_bins"].items()) + ".")
    add("- Các dt phổ biến nhất (ms: số lần): " + ", ".join(f"{k}: {v}" for k, v in t["dt_unique_top"].items()) + ".\n")
    add("**Số thực thể mỗi frame** (b = bóng, p = cầu thủ; đếm ở cấp event):\n")
    add("- " + ", ".join(f"{k}: {v}" for k, v in t["frame_shape_top"].items()) + ".")
    add(f"- Frame đủ 1 bóng + 5 + 5: **{100 * t['frames_complete_ratio_event_level']:.2f}%** cấp event, {100 * t['frames_complete_ratio_unique']:.2f}% cấp frame duy nhất; tỉ lệ frame thiếu **{100 * (1 - t['frames_complete_ratio_unique']):.2f}%**.")
    add(f"- Nguyên nhân: cell 11 xóa từng dòng có tọa độ ngoài sân. JSON gốc trận {RAW_GAME_ID}: {raw['frames_with_11']}/{raw['unique_frames']} frame đủ 11 ({100 * raw_complete:.2f}%), "
        f"{raw['coords_out_of_court']}/{raw['coords']} tọa độ ngoài sân. CSV cùng trận: {100 * t['complete_ratio_first_game']:.2f}%.\n")
    add("**Tọa độ** (p1, p50, p99 là cận trên của bin 1 ft):\n")
    add("| Trục | min | p1 | p50 | p99 | max |\n|---|---|---|---|---|---|")
    for name, c in t["coords"].items():
        if name != "player_z":
            add(f"| {name} | {c['min']:.2f} | {c['p1']:.0f} | {c['p50']:.0f} | {c['p99']:.0f} | {c['max']:.2f} |")
    add(f"\nĐơn vị là feet: x trong [0, 94], y trong [0, 50], trung vị ở giữa sân. Mọi dòng nằm trong sân là **do cell 11 đã lọc**, không phải do dữ liệu gốc sạch. `z` của cầu thủ luôn bằng 0 (số dòng z khác 0: {t['player_z_nonzero']}).\n")
    add("**NaN và trùng lặp:**\n")
    add(f"- NaN = 0 ở mọi cột, nhưng cột `game_clock` có {t['rows_720']} dòng ({100 * t['rows_720'] / n_rows:.2f}%) bằng 720: đó là giá trị `fillna(720)` của cell 11, không phải số đo. Cell 11 còn ffill trong event nên một phần giá trị thiếu đã bị che; JSON trận {RAW_GAME_ID} có {raw['null_shot_clock_frames']}/{raw['unique_frames']} frame shot clock null.")
    add(f"- Trùng trong cùng event (timestamp, player_id): {t['dup_rows_within_event']} dòng. Trùng giữa các event: {t['frames_event_level']} frame cấp event chỉ còn **{t['frames_unique']} frame duy nhất** (lặp {t['frame_repeat_factor']:.2f} lần). Cùng timestamp lệch vị trí bóng: {t['same_ts_ball_conflicts']} frame.")
    add("- **Hai cột clock bị đảo:** `shot_clock` trong file là game clock, `game_clock` là shot clock. JSON gốc có dạng `[quarter, ts, game_clock, shot_clock, ...]`; dòng đầu file có `shot_clock=720`, `game_clock=24`. `possession_summary.csv` thì đúng tên, nên không áp dụng phép đổi tên của `cell_22.txt`/`cell_23.txt` cho nó.\n")
    add(f"**Bóng và đội:** bóng là `player_id == -1`, luôn đi cùng `team_id == -1` (lệch: {t['ball_team_mismatch']} dòng; {t['n_ball_rows']} dòng bóng). Cầu thủ có `team_id` thật; số event theo số đội: {t['n_teams_per_event']}. File **không có cột cho biết đội nào tấn công**.\n")

    add("## 2. Khả năng dựng tensor [T, 11, 2]\n")
    add(f"Mẫu {SAMPLE_SIZE} possession (`default_rng({SEED})`), hạ về 5 fps theo lưới {BIN_MS} ms, chỉ giữ frame đủ thực thể, đội giữ bóng xếp vào 0-4, kiểm bằng schema `Possession`:\n")
    add(f"- Dựng được **{ten['sample_built']}/{SAMPLE_SIZE}**; qua schema {ten['sample_schema_ok']}/{SAMPLE_SIZE}. T ở 5 fps: min {ten['sample_T5']['min']:.0f}, trung vị {ten['sample_T5']['p50']:.1f}, max {ten['sample_T5']['max']:.0f}.")
    add(f"- **{ten['sample_missing_frames']}/{SAMPLE_SIZE} possession có frame thiếu cầu thủ hoặc bóng**; {ten['sample_gap_over_500ms']}/{SAMPLE_SIZE} có đoạn đứt trên 500 ms sau khi bỏ frame thiếu; {ten['sample_substitution']}/{SAMPLE_SIZE} có hơn 5 cầu thủ một đội trong event; đội giữ bóng trùng `team_offense` ở {ten['sample_mode_agrees_holder']}/{SAMPLE_SIZE}.")
    add("\n| game | event | Q | frame | đủ | T5 | gap max (ms) | cầu thủ/đội max | clock nhảy | duration | giữ bóng = team_offense | hướng bóng | hướng cú ném | đa số hiệp | schema |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    side = lambda v: "-" if v is None else ("phải" if v else "trái")
    for r in ten["sample"]:
        same = "có" if r["holder_team"] == r["team_offense"] else "không"
        add(f"| {r['game_id']} | {r['event_id']} | {r['quarter']} | {r['n_frames']} | {r['n_complete']} | {r['T5']:.0f} | {r['max_gap_ms']:.0f} | {r['max_team_players']:.0f} | {r['n_clock_resets']} | {r['duration_sec']:.2f} | {same} | {side(r['attack_right_ball'])} | {side(r['attack_right_shot'])} | {side(r['majority'])} | {'ok' if r['schema_ok'] is True else 'lỗi'} |")
    add(f"\nToàn bộ {ten['all_n']} possession: dựng được {ten['all_built']}; {ten['all_missing_frames_pct']:.1f}% có frame thiếu; {ten['all_gap_over_500ms_pct']:.1f}% có đoạn đứt trên 500 ms; {ten['all_substitution_pct']:.1f}% có hơn 5 cầu thủ một đội; T5 trên 300: {ten['T5_over_300']}, dưới 10: {ten['T5_under_10']}.\n")
    add(STATS_HEADER)
    add(stats_row("T5 mẫu 20", ten["sample_T5"], 1))
    add(stats_row("T5 cấp event", ten["all_T5"], 1))
    add(stats_row("T5 cắt theo frame", seg["T5"], 1))
    add("\n**Hướng tấn công, không dùng meta.** Mốc so sánh: đa số trong từng (game, đội, hiệp), vì một đội chỉ tấn công một rổ trong mỗi nửa trận. Đội lấy từ người gần bóng nhất (≤ 3 ft, bóng thấp hơn 9 ft).\n")
    add("| Cách suy ra | Trên đơn vị | Khớp đa số hiệp | Đổi hướng sau nghỉ giữa trận | Hai đội ngược hướng |\n|---|---|---|---|---|")
    de, ds = ten["direction_events"], seg["direction"]
    add(f"| Trung vị x của bóng ở nửa sau | event | {ten['direction_ball_vs_majority_pct']:.1f}% | {100 * de['team_game_flip_at_halftime']:.0f}% của {de['team_game_pairs']} cặp | {de['opponents_opposite_pct']:.0f}% của {de['game_half_pairs']} |")
    add(f"| x của lần cuối bóng cao ≥ {SHOT_Z_FT:.0f} ft (thay cho vị trí ném) | event, có ở {ten['direction_shot_available_pct']:.1f}% | {ten['direction_shot_vs_majority_pct']:.1f}% | không đo | không đo |")
    add(f"| Trung vị x của bóng ở nửa sau | possession cắt theo frame | {100 * ds['agree_with_half_majority']:.1f}% | {100 * ds['team_game_flip_at_halftime']:.0f}% của {ds['team_game_pairs']} cặp | {ds['opponents_opposite_pct']:.0f}% của {ds['game_half_pairs']} |")
    add("\nSuy luận: dùng **đa số theo (game, đội, hiệp)** làm hướng, không dùng từng possession riêng lẻ, và không dùng vị trí ném cuối. Hiệp phụ cần xử lý riêng vì chưa đo. Chưa có play-by-play nên đội giữ bóng và hướng chưa được đối chiếu với ground truth.\n")
    add(f"**Possession cắt theo frame** (thiết kế trong `SmartCoach_Stage1_fixed.ipynb`; thư mục output `stage1_output` tồn tại = {m['fixed_notebook_output_exists']}, nên chưa thấy dấu hiệu notebook đó đã chạy ở đây): khử trùng frame rồi cắt khi shot clock nhảy lên, đổi hiệp hoặc đứt trên 500 ms, giữ 2-24,5 s. Được **{seg['n']} possession**; {seg['fully_complete_pct']:.1f}% đủ frame hoàn toàn; trung vị tỉ lệ frame đủ {seg['complete_ratio']['p50']:.3f}; độ tin cậy đội giữ bóng trung bình {seg['offense_conf']['mean']:.3f} (so với {lab['holder_conf']['mean']:.3f} ở cấp event); dưới 0,6: {seg['conf_under_0_6']}. Đây là đếm thử trên frame của CSV, chưa dựng tensor cho các possession này.\n")

    add("## 3. possession_summary.csv\n")
    add(f"- Cột: {', '.join(s['columns'])}.")
    add(f"- **{s['n']} dòng, {s['n_games']} game.** Theo game: " + ", ".join(f"{k}: {v}" for k, v in s["per_game"].items()) + ".")
    add("- Theo hiệp: " + ", ".join(f"Q{k}: {v}" for k, v in s["quarter"].items()) + ".\n")
    add(STATS_HEADER)
    add(stats_row("duration_sec", s["duration"]))
    add(stats_row("shot_clock_start", s["shot_clock_start"]))
    add(stats_row("shot_clock_end", s["shot_clock_end"]))
    add(stats_row("game_clock_start", s["game_clock_start"]))
    add(stats_row("frame / 25 / duration", s["frames_over_duration_ratio"]))
    add(f"\n- **Khớp khóa (game_id, event_id):** summary có trong tracking {s['keys_in_tracking_pct']:.2f}%; tracking có trong summary {s['tracking_in_summary_pct']:.2f}% (cell 15 lọc từ {t['n_events']} xuống {s['n']}); tactic có trong summary {s['tactic_in_summary_pct']:.2f}%. So khớp sau khi đưa khóa về int.")
    add(f"- **Trùng:** khử trùng theo giá trị còn {s['dedup_by_values']}; theo (game, ts đầu, ts cuối) còn {s['dedup_by_time_span']}. `cell_23.txt` ghi trong chú thích 2660 → 1509, không khớp output notebook và số đo này.")
    add(f"- **Duration không đáng tin:** {100 * s['duration_off_by_over_25pct']:.1f}% possession có thời lượng theo frame lệch trên 25% so với `duration_sec` (trung vị tỉ số {s['frames_over_duration_ratio']['p50']:.2f}). Suy luận: max − min của clock không có nghĩa khi event chứa lần clock nhảy lên.\n")

    add("## 4. tactic_suggestions.csv (`label_source=weak`)\n")
    add(f"| Lớp | {s['n']} dòng | % | Sau khử trùng | % | Tỉ lệ hòa điểm |\n|---|---|---|---|---|---|")
    for c in lab["distribution"]:
        add(f"| {c} | {lab['distribution'][c]} | {lab['distribution_pct'][c]:.1f} | {lab['distribution_dedup'][c]} | {lab['distribution_dedup_pct'][c]:.1f} | {lab['tie_pct_by_class'][c]:.1f}% |")
    add(f"\n- confidence: mean {lab['confidence']['mean']:.3f}, trung vị {lab['confidence']['p50']:.2f}, min {lab['confidence']['min']:.2f}, max {lab['confidence']['max']:.2f}. Giá trị phổ biến: " + ", ".join(f"{k}: {v}" for k, v in lab["confidence_top"].items()) + ".")
    add(f"- needs_manual_review: {lab['needs_review']} ({lab['needs_review_pct']:.2f}%); trùng hoàn toàn với `confidence < 0.4` ở {100 * lab['needs_review_equals_conf_lt_0_4']:.0f}% dòng.")
    add("- Chênh giữa điểm cao nhất và nhì: " + ", ".join(f"{k}: {v}" for k, v in lab["margin_counts"].items()) + ".\n")
    add("**Luật (cell 19 của `[iTECH] _ CODE.ipynb`, hàm `suggest_tactic`; đặc trưng ở cell 17-18):**\n")
    add("| Lớp | Điều kiện | Điểm |\n|---|---|---|")
    add("| fast_break | duration_sec < 6 và ball_speed_early > ball_speed_mid | +2 |")
    add("| fast_break | avg_speed > q75 | +1 |")
    add("| isolation | avg_spacing > q70 | +1 |")
    add("| isolation | avg_variance < q30 | +2 |")
    add("| pick_and_roll | ball_speed_late > ball_speed_early | +1 |")
    add("| pick_and_roll | 40 < ball_x_mean < 60 | +1 |")
    add("| pick_and_roll | n_players_paint < 0,3 | +1 |")
    add("| motion_offense | avg_variance > q60 | +2 |")
    add("| motion_offense | duration_sec > q60 | +1 |")
    add(f"\nNhãn = điểm cao nhất, hòa thì lấy theo thứ tự dict (fast_break, pick_and_roll, isolation, motion_offense); confidence = điểm cao nhất / tổng điểm. Ngưỡng q là phân vị trên toàn bộ {s['n']} dòng.\n")
    add(f"**Kiểm chứng:** chạy lại luật từ tracking khớp {lab['repro_label_match_pct']:.2f}% nhãn, {lab['repro_all_scores_match_pct']:.2f}% cả 4 điểm, trên {lab['rows_compared']} dòng.\n")
    add("**Điểm yếu của luật (đã đo):**\n")
    add(f"- {lab['tie_pct']:.1f}% nhãn có hòa điểm ở vị trí cao nhất. `fast_break` đứng đầu thứ tự nên thắng {lab['fast_break_ties_won_by_order']}/{lab['fast_break_total']} nhãn của nó bằng hòa điểm; {lab['all_zero_labelled_fast_break']}/{lab['all_zero_scores']} possession toàn điểm 0 cũng thành `fast_break`.")
    add(f"- {lab['fast_break_with_duration_ge_6']}/{lab['fast_break_total']} nhãn `fast_break` có duration ≥ 6 s, tức không đạt điều kiện chính của chính lớp đó.")
    add(f"- `team_offense` là mode của `team_id`: chỉ khớp đội giữ bóng {lab['mode_agrees_with_holder_pct']:.1f}%, trùng team_id nhỏ hơn của trận {lab['mode_equals_min_team_pct']:.1f}%. Tính lại avg_spacing, avg_variance, n_players_paint theo đội giữ bóng làm đổi **{lab['label_change_if_holder_team_pct']:.1f}%** nhãn. Lưu ý đội giữ bóng cấp event có độ tin cậy trung bình {lab['holder_conf']['mean']:.3f}, {lab['holder_conf_under_0_6']} event dưới 0,6, vì một event có thể gộp nhiều lượt (suy luận).")
    add("- Suy luận từ mã nguồn: `40 < ball_x_mean < 60` là quanh giữa sân, không phải vùng ném phạt như chú thích; `n_players_paint` tính cả hai đầu sân, không phải vùng sơn; không điều kiện nào quan sát động tác chắn người. Phân vị tính trên toàn bộ dữ liệu nên đổi tập dữ liệu là đổi luật.\n")

    add("## 5. sequences_raw.pkl\n")
    add(f"- `{seq['type']}` {seq['n']} mục; shape: {seq['shapes']}; khóa ví dụ `{seq['key_example']}`; khóa có trong summary {seq['keys_in_summary_pct']:.2f}%.")
    add("- **(50, 6) là** 50 bước, 6 cột `[ball_x, ball_y, ball_z, centroid_x_offense, centroid_y_offense, spread_offense]` (cell 18), nội suy tuyến tính về đúng 50 bước.")
    add(f"- Kiểm chứng: hàng đầu khớp vị trí bóng đầu tiên trong tracking ở {seq['first_row_equals_first_ball_pct']:.2f}% của {seq['n_first_row_checked']} mục.")
    add(f"- Số frame gốc bị co giãn về 50: min {seq['raw_lengths_stretched_to_50']['min']:.0f}, trung vị {seq['raw_lengths_stretched_to_50']['p50']:.0f}, max {seq['raw_lengths_stretched_to_50']['max']:.0f}.")
    add("- **Quyết định: bỏ.** Không có tọa độ từng cầu thủ nên không thành `[T, 11, 2]`; thang thời gian đã mất; centroid và spread theo `team_offense` sai; còn mang lỗi trùng event.\n")

    add("## 6. Rủi ro\n")
    add(f"### (a) Circularity\n\nCác đầu vào của luật so với `configs/features.yaml`. rho là Spearman trên {lab['rows_compared']} event; cả đặc trưng lẫn đầu vào đều chịu lỗi cấp event ở trên. Ngưỡng xem là trùng mạnh: |rho| ≥ {RHO_OVERLAP}.\n")
    add("| Đầu vào luật | Dùng cho lớp | Đặc trưng gần nhất | rho (đội Stage 1) | rho (đội giữ bóng) | Trùng mạnh? |\n|---|---|---|---|---|---|")
    used = {"duration_sec": "fast_break, motion_offense", "ball_speed_early": "fast_break, pick_and_roll", "ball_speed_mid": "fast_break", "ball_speed_late": "pick_and_roll", "avg_speed": "fast_break", "avg_spacing": "isolation", "avg_variance": "isolation, motion_offense", "ball_x_mean": "pick_and_roll", "n_players_paint": "pick_and_roll"}
    strong = []
    for col, rows in risk["overlap"].items():
        r = rows[0]
        hit = max(abs(r["rho_stage1_team"]), abs(r["rho_holder_team"])) >= RHO_OVERLAP
        if hit:
            strong.append(f"{col} ~ {r['feature']}")
        add(f"| {col} | {used[col]} | {r['feature']} | {r['rho_stage1_team']:.2f} | {r['rho_holder_team']:.2f} | {'có' if hit else 'không'} |")
    add(f"\nTrùng mạnh: {'; '.join(strong)}.\n")
    add("Suy luận:\n")
    add("- Không đặc trưng nào của `features.yaml` trùng công thức với đầu vào luật, nhưng có các nhóm đo cùng đại lượng: `ball_speed_*` với tốc độ bóng; `nearest_player_speed_*` với avg_speed; `ball_path_length` với duration và avg_variance; `offense_spread_*`, `offense_hull_area_*` với avg_spacing.")
    add("- `ball_x_mean` và `n_players_paint` không có đặc trưng bảng tương đương, và đặc trưng bảng không chia early/mid/late. Vì vậy model bảng có thể không chép trọn luật, còn model chuỗi nhận trực tiếp quỹ đạo nên về nguyên tắc có thể tính lại phần lớn đầu vào.")
    add("- Trong cả hai trường hợp, điểm số cao trên nhãn weak chỉ nói model chép luật tốt đến đâu, không nói model nhận ra chiến thuật thật. Cần tập gán tay để đo.\n")
    add("### (b) Lệch lớp\n")
    add(f"Tỉ lệ lớp lớn nhất / nhỏ nhất: {lab['imbalance_ratio']:.2f} ({s['n']} dòng), {lab['imbalance_ratio_dedup']:.2f} (sau khử trùng). Lớp nhỏ nhất là `fast_break` với {lab['distribution_dedup_pct']['fast_break']:.1f}%. Lệch vừa phải và do ngưỡng phân vị của luật tạo ra, nên không phản ánh tần suất chiến thuật thật (suy luận). Vấn đề lớn hơn là độ đúng của nhãn, không phải lệch lớp.\n")
    add("Sau khử trùng, theo game:\n")
    add("| game | " + " | ".join(CLASSES) + " |\n|---|---|---|---|---|")
    for g, row in lab["by_game"].items():
        add(f"| {g} | " + " | ".join(str(row.get(c, 0)) for c in CLASSES) + " |")
    add("\n### (c) Chia theo game\n")
    add(f"`split_by_game` thật cho {t['n_games']} game ra **{dedup['n_games_per_split']}** (train/val/test), không phải 70/15/15 chính xác. Với seed {SEED}, sau khử trùng: {seed42['possessions']} possession; val = game {seed42['games']['val']}, test = game {seed42['games']['test']}.\n")
    add("| split | " + " | ".join(CLASSES) + " |\n|---|---|---|---|---|")
    for name, row in seed42["class_counts"].items():
        add(f"| {name} | " + " | ".join(str(row[c]) for c in CLASSES) + " |")
    vm, tm = dedup["val_min_class_over_20_seeds"], dedup["test_min_class_over_20_seeds"]
    add(f"\nQua 20 seed, số mẫu lớp nhỏ nhất: val từ {vm['min']:.0f} đến {vm['max']:.0f}, test từ {tm['min']:.0f} đến {tm['max']:.0f}. Với seed {SEED}, {seed42['eval_teams_in_train']}/{seed42['eval_teams']} đội ở val + test cũng xuất hiện ở train; các đội {busiest[0][0]} và {busiest[1][0]} có mặt ở {busiest[0][1]} và {busiest[1][1]} trong {t['n_games']} trận. **Kết luận: chia được về kỹ thuật, nhưng chưa đủ để báo cáo khái quát hóa**: val chỉ {dedup['n_games_per_split'][1]} game, kết quả phụ thuộc mạnh vào seed (suy luận).\n")
    add("### (d) Tương quan T/duration với nhãn\n")
    add("| Đại lượng | eta² với nhãn | p Kruskal-Wallis | " + " | ".join(f"trung vị {c}" for c in CLASSES) + " |\n|---|---|---|---|---|---|---|")
    for name, a in risk["association_with_label"].items():
        add(f"| {name} | {a['eta2']:.3f} | {a['kruskal_p']:.1e} | " + " | ".join(f"{a['median_by_class'][c]:.1f}" for c in CLASSES) + " |")
    add(f"\n`duration_sec` là đầu vào trực tiếp của hai lớp nên rò rỉ theo cấu trúc. rho(duration, T5) = {risk['duration_T5_rho']:.2f}. Đặc trưng tương quan mạnh nhất với T5: " + ", ".join(f"{k} {v:.2f}" for k, v in risk["feature_T_rho_top"].items()) + ". eta² lớn nhất giữa đặc trưng và nhãn: " + ", ".join(f"{k} {v:.3f}" for k, v in risk["feature_eta2_top"].items()) + ". Không huấn luyện model nên chưa đo được độ chính xác chỉ dựa vào T.\n")

    add("## 7. Đề xuất cho 3.4b (chưa thực hiện)\n")
    add("### Danh sách việc\n")
    for i, task in enumerate([
        "Chốt số trận với người duyệt (xem phương án bên dưới), thêm `py7zr` vào requirements nếu giải nén bằng Python (venv hiện chưa có).",
        "`sportvu_parser.py`: đọc **JSON gốc**, không dùng CSV; khử trùng frame theo (quarter, timestamp); đúng tên clock; không fill shot clock; clip tọa độ thay vì xóa dòng.",
        "`possession_splitter.py`: cắt theo shot clock, đứt frame và đổi hiệp; bỏ đoạn bóng chết; hạ về 5 fps; xử lý đổi người trong possession.",
        "Suy ra đội tấn công từ người giữ bóng và hướng từ đa số (game, đội, hiệp); loại possession độ tin cậy thấp; viết test. Nếu có hoopR thì đối chiếu với play-by-play.",
        "`weak_labeler.py` viết lại, ghi `label_source=weak`: không dùng `team_offense` cũ, hòa điểm thì bỏ phiếu trắng thay vì theo thứ tự, ngưỡng cố định và không tính từ val/test, cân nhắc bỏ duration khỏi luật.",
        "Xuất 200-300 possession phân tầng để nhóm gán tay; nhóm phải chốt định nghĩa nhãn trước.",
        "Đo lại: rò rỉ T, chồng lấn đặc trưng với luật mới, phân bố lớp theo game; sửa `configs/features.yaml` nếu cần.",
    ], 1):
        add(f"{i}. {task}")
    add("\n### Ước lượng thời gian trên CPU (suy luận từ số đo một trận; chưa chạy)\n")
    add("| Việc | Ước lượng | Cơ sở |\n|---|---|---|")
    add(f"| Đọc JSON cho {t['n_games']} trận | ~{raw['parse_seconds'] * t['n_games']:.0f} s | {raw['parse_seconds']:.1f} s/trận ({raw['size_mb']:.0f} MB), đã đo |")
    add(f"| Đọc JSON cho {usable_archives} file | ~{est_parse_min:.0f} phút | cùng tốc độ, chưa tính giải nén và cắt possession |")
    add("| Giải nén `.7z` | chưa biết | `py7zr` chưa cài nên chưa đo |")
    add(f"| Lưu tensor | ~{est_possessions:.0f} possession, ~{est_tensor_gb:.2f} GB float32 nếu dùng hết {usable_archives} trận | {possessions_per_game:.0f} possession/trận, T5 trung bình {seg['T5']['mean']:.1f} |")
    add(f"| Quét lại CSV {t['file_size_gb']:.2f} GB | {t['scan_seconds']:.0f} s | đã đo, không cần nếu chuyển sang JSON |")
    add("\nCần xử lý theo từng trận và ghi ra đĩa, không giữ hết trong RAM.\n")
    add("### Ba phương án nếu ít game hoặc nhãn lệch\n")
    add(f"- **A (khuyến nghị): mở rộng số trận từ `.7z` có sẵn.** Có {arc['n_files']} file, {arc['n_unique_games']} trận khác nhau sau khi bỏ tiền tố tên ở {arc['n_odd_names']} file (vd. `{arc['odd_name_examples'][0] if arc['odd_name_examples'] else '-'}`); {arc['n_teams']} đội. {arc['n_under_1mb']} file dưới 1 MB cần loại, nhỏ nhất: " + ", ".join(f"`{name}` {size} byte" for name, size in arc["smallest"]) + f". Bắt đầu với 30-60 trận phủ đủ đội để giữ thời gian chạy vừa phải. Rủi ro: {usable_archives} file còn lại chưa được giải nén thử.")
    add(f"- **B: giữ {t['n_games']} trận, dùng leave-one-game-out ({t['n_games']} fold).** Không cần dữ liệu mới và cho biết độ dao động giữa các trận, nhưng vẫn ít đội, thời gian huấn luyện gấp {t['n_games']} lần, và mỗi fold phải tính lại ngưỡng luật nếu ngưỡng theo phân vị.")
    add("- **C: đánh giá chính trên tập gán tay, nhãn weak chỉ dùng để huấn luyện;** với lệch lớp thì dùng class weight đã có (`compute_class_weights`), macro-F1, và cho phép bỏ phiếu trắng thay vì ép thành 4 lớp. Tốn công gán tay, nhưng là cách duy nhất trả lời được \"model có nhận ra chiến thuật không\". Nên kết hợp với A.\n")

    add("## Bảng tổng hợp\n")
    add("| Câu hỏi | Trả lời | Bằng chứng | Độ chắc |\n|---|---|---|---|")
    rows = [
        ("Số dòng, game, event", f"{n_rows} dòng, {t['n_games']} game, {t['n_events']} event", "đọc chunk, mục 1", "đã đo"),
        ("Thời gian đọc theo chunk", f"đọc {t['read_seconds']:.0f} s, cả quét {t['scan_seconds']:.0f} s, RAM đỉnh {t['peak_rss_mb']:.0f} MB", f"chunksize={t['chunk_rows']}", "đã đo"),
        ("Có 25 fps không", f"Có: {t['fps_from_main_band']:.2f} fps", f"dt 36-44 ms chiếm {100 * t['dt_unique_bins']['36-44']:.2f}%", "đã đo"),
        ("Đủ 10+1 mỗi frame không", f"Không: thiếu {100 * (1 - t['frames_complete_ratio_unique']):.2f}% frame, chủ yếu do Stage 1 xóa dòng", f"JSON {100 * raw_complete:.2f}% so với CSV {100 * t['complete_ratio_first_game']:.2f}% (1 trận)", "tỉ lệ đã đo; nguyên nhân suy luận"),
        ("Đơn vị tọa độ, trong sân không", "Feet; trong 94x50 sau khi Stage 1 đã lọc", f"x max {t['coords']['player_x']['max']:.2f}, y max {t['coords']['player_y']['max']:.2f}; cell 11", "đã đo"),
        ("NaN, trùng", f"NaN 0 nhưng {t['rows_720']} dòng clock giả 720; frame lặp {t['frame_repeat_factor']:.2f} lần", f"{t['frames_event_level']} so với {t['frames_unique']} frame", "đã đo"),
        ("Phân biệt bóng, đội", "player_id = -1 là bóng; team_id là đội; không có cột đội tấn công", f"lệch {t['ball_team_mismatch']} dòng", "đã đo"),
        ("Dựng [T,11,2] được không", f"Được về shape: {ten['sample_built']}/{SAMPLE_SIZE}, nhưng {ten['sample_missing_frames']}/{SAMPLE_SIZE} thiếu frame và event không phải possession", "mẫu seed 42, schema Possession", "đã đo"),
        ("T ở 5 fps", f"Mẫu: trung vị {ten['sample_T5']['p50']:.1f}, {ten['sample_T5']['min']:.0f}-{ten['sample_T5']['max']:.0f}; cắt theo frame: trung vị {seg['T5']['p50']:.0f}, {seg['T5']['min']:.0f}-{seg['T5']['max']:.0f}", "mục 2", "đã đo"),
        ("Hướng tấn công", f"Đa số theo (game, đội, hiệp); từng possession khớp {100 * ds['agree_with_half_majority']:.1f}%", f"đổi hướng {100 * ds['team_game_flip_at_halftime']:.0f}%, hai đội ngược hướng {ds['opponents_opposite_pct']:.0f}%", "độ nhất quán đã đo; chưa có ground truth"),
        ("possession_summary", f"{s['n']} dòng, {s['n_games']} game, chỉ {s['dedup_by_values']} không trùng; duration lệch trên 25% ở {100 * s['duration_off_by_over_25pct']:.1f}%", "mục 3", "đã đo"),
        ("Khớp khóa với tracking", f"{s['keys_in_tracking_pct']:.2f}% summary; {s['tracking_in_summary_pct']:.2f}% tracking", "so khớp (game_id, event_id) int", "đã đo"),
        ("Phân bố nhãn weak", ", ".join(f"{k} {v}" for k, v in lab["distribution"].items()), "value_counts", "đã đo"),
        ("Luật gán nhãn", "Đã tìm ra: cell 19", f"tái lập {lab['repro_label_match_pct']:.2f}% nhãn", "đã đo"),
        ("Nhãn có đáng tin không", f"Không làm ground truth: hòa điểm {lab['tie_pct']:.1f}%, đổi {lab['label_change_if_holder_team_pct']:.1f}% nếu đổi đội", "mục 4", "độ bất ổn đã đo; độ đúng với chiến thuật thật chưa biết"),
        ("sequences_raw.pkl", "Đặc trưng tổng hợp (50,6); bỏ", f"hàng đầu khớp bóng {seq['first_row_equals_first_ball_pct']:.2f}%; cell 18", "đã đo"),
        ("Circularity", f"Trùng mạnh: {'; '.join(strong)}", f"Spearman, ngưỡng {RHO_OVERLAP}", "rho đã đo; hệ quả suy luận"),
        ("Lệch lớp", f"{lab['imbalance_ratio_dedup']:.2f} lần, vừa phải", "sau khử trùng", "đã đo"),
        ("Đủ game cho 70/15/15 không", f"Chạy được ({dedup['n_games_per_split']}) nhưng chưa đủ để báo cáo khái quát hóa", f"lớp nhỏ nhất ở val thấp nhất {vm['min']:.0f} mẫu", "số đã đo; kết luận suy luận"),
        ("T/duration với nhãn", f"eta² duration {risk['association_with_label']['duration_sec']['eta2']:.3f}, T5 {risk['association_with_label']['T5_event']['eta2']:.3f}; duration là đầu vào luật", "Kruskal-Wallis", "đã đo"),
        ("Độ chính xác chỉ dựa vào T", "Chưa biết", "không huấn luyện trong 3.4a", "chưa biết"),
        ("Dữ liệu có thêm trận không", f"{arc['n_files']} `.7z`, {arc['total_gb']:.2f} GB; {arc['n_under_1mb']} file dưới 1 MB", "glob, chưa giải nén", "số file đã đo; số trận dùng được chưa biết"),
    ]
    for row in rows:
        add("| " + " | ".join(row) + " |")
    add("")
    return "\n".join(lines)


def load_inputs():
    summary = pd.read_csv(PARENT / "possession_summary.csv")
    summary["game_id"] = summary["game_id"].astype(int)
    summary["event_id"] = summary["event_id"].astype(int)
    tactics = pd.read_csv(PARENT / "tactic_suggestions.csv")
    rng = np.random.default_rng(SEED)
    picks = rng.choice(len(summary), size=SAMPLE_SIZE, replace=False)
    sample_keys = [(int(summary.game_id.iloc[i]), int(summary.event_id.iloc[i])) for i in sorted(picks)]
    with open(REPO_ROOT / "configs" / "features.yaml", encoding="utf-8") as f:
        feature_names = yaml.safe_load(f)["possession_features"]
    return summary, tactics, sample_keys, feature_names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse-scan", action="store_true", help="reuse the cached scan and raw JSON timing")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scan_path = CACHE_DIR / "scan.pkl"
    summary, tactics, sample_keys, feature_names = load_inputs()

    if args.reuse_scan:
        with open(scan_path, "rb") as f:
            scan, raw_json = pickle.load(f)
    else:
        scan = scan_tracking(PARENT / "tracking_data_clean.csv", summary, set(sample_keys), feature_names)
        print(f"scan: {scan['scan_seconds']:.0f}s, read {scan['read_seconds']:.0f}s, rows {scan['n_rows']}")
        raw_json = analyse_raw_json(RAW_JSON_SAMPLE)
        with open(scan_path, "wb") as f:
            pickle.dump((scan, raw_json), f)

    started = time.perf_counter()
    metrics = analyse(scan, summary, tactics, sample_keys, feature_names)
    metrics["analysis_seconds"] = time.perf_counter() - started
    metrics["raw_json"] = raw_json
    metrics["archives"] = analyse_archives()
    metrics["fixed_notebook_output_exists"] = (PARENT / "stage1_output").exists()
    metrics["git_commit"] = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    ).stdout.strip()

    with open(CACHE_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    print(f"metrics: {CACHE_DIR / 'metrics.json'}")
    with open(CACHE_DIR / "metrics.json", encoding="utf-8") as f:
        report = render(json.load(f))
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
