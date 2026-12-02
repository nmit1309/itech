"""
Split SportVU frames into possessions and build [T, 11, 2] tensors.

Rules live in configs/possession.yaml. Everything here is derived from clocks and
geometry in GameFrames; Stage 1 CSVs, event ids and any meta field are not inputs.
Event windows are only used by event_alignment, which measures agreement, and by run_events, which
records (3d-0) which SportVU eventIds overlap each run so a possession can be joined to play-by-play;
neither changes any boundary, team, direction or tensor.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from smartcoach.data.dataset import flip_court
from smartcoach.data.sportvu import PLAYERS_PER_TEAM, GameFrames
from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT, LabelSource, Possession

HALF_COURT_X = COURT_LENGTH_FT / 2
MS_PER_S = 1000.0

# Drop reasons, in the order they are checked
FRAGMENT = "fragment"
SHOT_CLOCK_OFF = "shot_clock_off"
TOO_FEW_COMPLETE = "too_few_complete_frames"
LOW_CONTROL = "low_control_confidence"
NO_DIRECTION = "no_direction"
NO_FRONTCOURT = "no_frontcourt"
LINEUP_CHANGE = "lineup_change"
INTERP_GAP = "interp_gap_exceeded"
INTERP_RATIO = "interp_ratio_exceeded"
TOO_SHORT = "too_short"
TOO_LONG = "too_long"


@dataclass
class Run:
    """A continuous live stretch of frames [start, end) with no reset inside."""
    start: int
    end: int


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    return pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy()


def find_shot_clock_resets(shot_clock: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Indices of frames that start a new shot clock period.
    The raw clock has short upward glitches, so a reset must survive a median
    filter. Comparison skips null frames, so a reset hidden by nulls still counts.
    """
    smooth = _rolling_median(shot_clock, cfg["shot_clock_median_frames"])
    known = np.flatnonzero(~np.isnan(smooth))
    if len(known) < 2:
        return np.array([], dtype=np.int64)
    jumps = np.diff(smooth[known]) >= cfg["min_reset_jump_s"]
    return known[1:][jumps]


def _shot_clock_running(shot_clock: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Running unless the filtered clock holds one value for long. Parts of some games
    report whole seconds only, so a plateau of about a second is still a running clock.
    The filter runs between resets, so it cannot flatten the frames around a reset.
    """
    running = np.zeros(len(shot_clock), dtype=bool)
    resets = find_shot_clock_resets(shot_clock, cfg)
    min_frames = cfg["shot_clock_frozen_min_s"] * MS_PER_S / cfg["frame_ms"]
    for start, end in zip(np.r_[0, resets], np.r_[resets, len(shot_clock)]):
        smooth = _rolling_median(shot_clock[start:end], cfg["shot_clock_median_frames"])
        changes = np.abs(np.diff(smooth)) > cfg["clock_running_eps_s"]
        changes |= np.isnan(smooth[1:]) != np.isnan(smooth[:-1])
        plateau = np.r_[0, np.cumsum(changes)]
        lengths = np.bincount(plateau)
        running[start:end] = (lengths[plateau] < min_frames) & ~np.isnan(smooth)
    return running


def live_mask(frames: GameFrames, cfg: dict) -> np.ndarray:
    """
    True where play is live: the game clock runs and the shot clock runs too.
    A null shot clock only counts as live when it is legitimately off late in a quarter.
    """
    live = np.zeros(frames.n_frames, dtype=bool)
    for quarter in np.unique(frames.quarter):
        idx = np.flatnonzero(frames.quarter == quarter)
        if len(idx) < 2:
            continue
        game = _rolling_median(frames.game_clock[idx], cfg["game_clock_median_frames"])
        shot = _rolling_median(frames.shot_clock[idx], cfg["shot_clock_median_frames"])
        game_running = np.diff(game, prepend=game[0] + 1.0) < -cfg["clock_running_eps_s"]
        shot_off = np.isnan(shot) & (game < cfg["shot_clock_off_below_s"])
        live[idx] = game_running & (_shot_clock_running(frames.shot_clock[idx], cfg) | shot_off)
    return live


def _bridge_holes(live: np.ndarray, timestamp_ms: np.ndarray, quarter: np.ndarray, max_hole_ms: float) -> np.ndarray:
    """Fill short non-live holes between live frames of the same quarter."""
    bridged = live.copy()
    idx = np.flatnonzero(live)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and quarter[a] == quarter[b] and timestamp_ms[b] - timestamp_ms[a] <= max_hole_ms:
            bridged[a:b] = True
    return bridged


def segment_runs(frames: GameFrames, cfg: dict) -> list[Run]:
    """Cut frames at shot clock resets, quarter changes, time gaps and dead balls."""
    if frames.n_frames == 0:
        return []
    live = _bridge_holes(
        live_mask(frames, cfg), frames.timestamp_ms, frames.quarter, cfg["max_dead_hole_s"] * MS_PER_S
    )
    cuts = np.zeros(frames.n_frames, dtype=bool)
    for quarter in np.unique(frames.quarter):
        idx = np.flatnonzero(frames.quarter == quarter)
        cuts[idx[0]] = True
        cuts[idx[find_shot_clock_resets(frames.shot_clock[idx], cfg)]] = True
        # A clock turning off hides later resets, so that stretch must not join a running period
        off = np.isnan(_rolling_median(frames.shot_clock[idx], cfg["shot_clock_median_frames"]))
        cuts[idx[1:][off[1:] != off[:-1]]] = True
    gaps = np.diff(frames.timestamp_ms) > cfg["max_time_gap_ms"]
    cuts[1:] |= gaps

    runs = []
    start = None
    for i in range(frames.n_frames):
        if start is not None and (not live[i] or cuts[i]):
            runs.append(Run(start, i))
            start = None
        if start is None and live[i]:
            start = i
    if start is not None:
        runs.append(Run(start, frames.n_frames))
    return runs


def infer_control(frames: GameFrames, run: Run, cfg: dict) -> tuple[int | None, float, int]:
    """
    Team nearest the ball while the ball is low and close to a player.
    Returns (team_id or None, share of votes for that team, number of votes).
    """
    slice_ = np.arange(run.start, run.end)
    slice_ = slice_[frames.complete[slice_]]
    if len(slice_) == 0:
        return None, 0.0, 0
    low = frames.ball[slice_, 2] <= cfg["control_max_ball_z_ft"]
    slice_ = slice_[low]
    if len(slice_) == 0:
        return None, 0.0, 0
    offsets = frames.player_xy[slice_] - frames.ball[slice_, None, :2]
    distance = np.hypot(offsets[..., 0], offsets[..., 1])
    nearest = distance.argmin(axis=1)
    close = distance[np.arange(len(slice_)), nearest] <= cfg["control_max_distance_ft"]
    votes = frames.team_ids[slice_[close], nearest[close]]
    if len(votes) == 0:
        return None, 0.0, 0
    team, count = Counter(votes.tolist()).most_common(1)[0]
    return int(team), count / len(votes), len(votes)


def raw_direction(frames: GameFrames, run: Run) -> int | None:
    """Half the ball spends the second half of the run in: +1 is the high-x basket."""
    x = frames.ball[(run.start + run.end) // 2:run.end, 0]
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return None
    return 1 if np.median(x) > HALF_COURT_X else -1


def resolve_directions(votes: list[tuple[int, int, int]]) -> tuple[dict, dict]:
    """
    Attack direction per (team, quarter) from (quarter, team, raw_direction) votes.
    The two teams of a quarter attack opposite baskets, so both vote on one sign.
    Returns (direction per (team, quarter), independent majority before pooling).
    """
    per_team = Counter()
    for quarter, team, direction in votes:
        per_team[(quarter, team)] += direction
    teams_by_quarter: dict = {}
    for quarter, team in per_team:
        teams_by_quarter.setdefault(quarter, []).append(team)

    directions, independent = {}, {}
    for quarter, teams in teams_by_quarter.items():
        for team in teams:
            if per_team[(quarter, team)] != 0:
                independent[(team, quarter)] = int(np.sign(per_team[(quarter, team)]))
        if len(teams) != 2:
            continue
        low, high = sorted(teams)
        score = per_team[(quarter, low)] - per_team[(quarter, high)]
        if score != 0:
            directions[(low, quarter)] = int(np.sign(score))
            directions[(high, quarter)] = -int(np.sign(score))
    return directions, independent


def find_last_shot(frames: GameFrames, run: Run, cfg: dict) -> dict | None:
    """
    Last moment the ball is at rim height near a rim, used only to audit direction.
    Searches slightly past the run end because a rim hit resets the shot clock.
    Returns the targeted direction and the release side of that shot.
    """
    pad = int(cfg["shot_search_after_s"] * MS_PER_S / cfg["frame_ms"])
    end = min(run.end + pad, frames.n_frames)
    ball = frames.ball[run.start:end]
    same_quarter = frames.quarter[run.start:end] == frames.quarter[run.start]
    rim_y = COURT_WIDTH_FT / 2
    rim_offset = cfg["rim_offset_ft"]
    at_low = np.hypot(ball[:, 0] - rim_offset, ball[:, 1] - rim_y)
    at_high = np.hypot(ball[:, 0] - (COURT_LENGTH_FT - rim_offset), ball[:, 1] - rim_y)
    near = np.minimum(at_low, at_high) <= cfg["rim_max_distance_ft"]
    height = (ball[:, 2] >= cfg["rim_min_z_ft"]) & (ball[:, 2] <= cfg["rim_max_z_ft"])
    hits = np.flatnonzero(near & height & same_quarter)
    if len(hits) == 0:
        return None
    hit = hits[-1]
    below = np.flatnonzero(ball[:hit, 2] <= cfg["release_max_z_ft"])
    release = below[-1] if len(below) else 0
    return {
        "target_direction": 1 if at_high[hit] < at_low[hit] else -1,
        "release_x": float(ball[release, 0]),
        "seconds_after_start": float(frames.timestamp_ms[run.start + hit] - frames.timestamp_ms[run.start]) / MS_PER_S,
    }


def build_tensor(frames: GameFrames, run: Run, offense_team: int, cfg: dict) -> tuple[dict | None, str | None]:
    """
    Resample a run to the target fps. Entities: 0-4 offense, 5-9 defense, 10 ball,
    players sorted by player_id inside each team. Grid points without a complete
    frame nearby are interpolated, within the configured limits.
    """
    idx = np.arange(run.start, run.end)
    complete = idx[frames.complete[idx]]
    if len(complete) == 0:
        return None, TOO_FEW_COMPLETE
    lineups = Counter(tuple(frames.player_ids[i]) for i in complete)
    lineup, lineup_count = lineups.most_common(1)[0]
    if 1 - lineup_count / len(idx) > cfg["max_interp_ratio"] and len(lineups) > 1:
        return None, LINEUP_CHANGE
    valid = complete[(frames.player_ids[complete] == np.array(lineup)).all(axis=1)]

    teams = frames.team_ids[valid[0]]
    if offense_team not in teams:
        return None, LOW_CONTROL
    offense_first = teams[0] == offense_team
    order = np.arange(10) if offense_first else np.r_[PLAYERS_PER_TEAM:10, 0:PLAYERS_PER_TEAM]

    times = frames.timestamp_ms[valid].astype(np.float64)
    step = MS_PER_S / cfg["target_fps"]
    grid = np.arange(times[0], times[-1] + 1e-6, step)
    right = np.searchsorted(times, grid).clip(1, len(times) - 1)
    left = right - 1
    nearest = np.where(grid - times[left] <= times[right] - grid, left, right)
    snapped = np.abs(times[nearest] - grid) <= cfg["snap_tolerance_ms"]

    interpolated = ~snapped
    if interpolated.any() and (times[right] - times[left])[interpolated].max() > cfg["max_interp_gap_ms"]:
        return None, INTERP_GAP
    ratio = float(interpolated.mean())
    if ratio > cfg["max_interp_ratio"]:
        return None, INTERP_RATIO

    entities = np.concatenate(
        [frames.player_xy[valid][:, order], frames.ball[valid][:, None, :2]], axis=1
    )
    trajectory = entities[nearest].copy()
    ball_z = frames.ball[valid[nearest], 2].copy()
    if interpolated.any():
        weight = ((grid - times[left]) / (times[right] - times[left]))[interpolated]
        lo, hi = entities[left[interpolated]], entities[right[interpolated]]
        trajectory[interpolated] = lo + (hi - lo) * weight[:, None, None]
        z = frames.ball[valid, 2]
        ball_z[interpolated] = z[left[interpolated]] + (z[right[interpolated]] - z[left[interpolated]]) * weight

    return {
        "trajectory": trajectory,
        "ball_z": ball_z,
        "interp_ratio": ratio,
        "player_ids": np.array(lineup)[order],
    }, None


def run_events(frames: GameFrames, run: Run) -> tuple[list[int], int | None, int | None]:
    """
    SportVU eventIds whose [first, last] timestamp window overlaps the run (sorted), the one with the
    largest overlap, and the one whose window covers the run's last frame with the latest start (the
    event the run ends in). Recording only: nothing downstream of segmentation reads these.
    """
    if len(frames.event_ids) == 0:
        return [], None, None
    t0, t1 = int(frames.timestamp_ms[run.start]), int(frames.timestamp_ms[run.end - 1])
    s, e = frames.event_start_ms, frames.event_end_ms
    overlap = np.minimum(e, t1) - np.maximum(s, t0)
    hit = overlap >= 0
    if not hit.any():
        return [], None, None
    ids = sorted(int(i) for i in frames.event_ids[hit])
    main = int(frames.event_ids[np.flatnonzero(hit)[np.argmax(overlap[hit])]])
    cover = np.flatnonzero((s <= t1) & (e >= t1))
    last = int(frames.event_ids[cover[np.argmax(s[cover])]]) if len(cover) else None
    return ids, main, last


def event_alignment(frames: GameFrames, runs: list[Run], tolerance_ms: float, shift_ms: float) -> dict:
    """
    Share of run starts within tolerance of an event boundary, and the same share
    at times shifted by shift_ms as a chance baseline. Measurement only.
    """
    if not len(runs) or not len(frames.event_start_ms):
        return {"n": 0, "near_event": 0, "near_event_shifted": 0}
    boundaries = np.sort(np.r_[frames.event_start_ms, frames.event_end_ms]).astype(np.float64)
    starts = frames.timestamp_ms[[r.start for r in runs]].astype(np.float64)

    def near(times):
        right = np.searchsorted(boundaries, times).clip(1, len(boundaries) - 1)
        return np.minimum(np.abs(times - boundaries[right]), np.abs(times - boundaries[right - 1])) <= tolerance_ms

    return {
        "n": len(runs),
        "near_event": int(near(starts).sum()),
        "near_event_shifted": int(near(starts + shift_ms).sum()),
    }


def process_game(frames: GameFrames, cfg: dict) -> tuple[list[Possession], list[dict], dict]:
    """
    Run the whole pipeline on one game.
    Returns usable possessions, one index row per run (with its drop reason) and
    the game's audit counters.
    """
    runs = segment_runs(frames, cfg)
    min_duration_ms = cfg["min_T"] * MS_PER_S / cfg["target_fps"]

    controls = [infer_control(frames, run, cfg) for run in runs]
    votes = []
    for run, (team, confidence, n_votes) in zip(runs, controls):
        long_enough = frames.timestamp_ms[run.end - 1] - frames.timestamp_ms[run.start] >= min_duration_ms
        direction = raw_direction(frames, run)
        if (team is not None and long_enough and direction is not None
                and confidence >= cfg["min_control_confidence"] and n_votes >= cfg["min_control_votes"]):
            votes.append((int(frames.quarter[run.start]), team, direction))
    directions, independent = resolve_directions(votes)

    possessions, rows = [], []
    group = -1
    previous = (None, None)
    for number, (run, (team, confidence, n_votes)) in enumerate(zip(runs, controls)):
        quarter = int(frames.quarter[run.start])
        trusted = team is not None and confidence >= cfg["min_control_confidence"] and n_votes >= cfg["min_control_votes"]
        # Method B groups consecutive runs of one team, a low confidence run stays in the current group
        if group < 0 or quarter != previous[0] or (trusted and team != previous[1]):
            group += 1
        previous = (quarter, team if trusted else previous[1])

        idx_slice = frames.shot_clock[run.start:run.end]
        known_shot = idx_slice[~np.isnan(idx_slice)]
        duration_s = float(frames.timestamp_ms[run.end - 1] - frames.timestamp_ms[run.start]) / MS_PER_S
        direction = directions.get((team, quarter)) if trusted else None
        shot = find_last_shot(frames, run, cfg)
        row = {
            "game_id": frames.game_id,
            "possession_id": f"{frames.game_id}_{number:04d}",
            "team_possession_id": f"{frames.game_id}_g{group:04d}",
            "quarter": quarter,
            "game_clock_start": round(float(frames.game_clock[run.start]), 2),
            "game_clock_end": round(float(frames.game_clock[run.end - 1]), 2),
            "shot_clock_start": round(float(known_shot[0]), 2) if len(known_shot) else None,
            "duration_s": round(duration_s, 2),
            "T": 0,
            "interp_ratio": None,
            "complete_ratio": round(float(frames.complete[run.start:run.end].mean()), 4),
            "offense_team": team if trusted else None,
            "control_confidence": round(confidence, 3),
            "attack_direction_source": direction,
            "raw_direction": raw_direction(frames, run),
            "shot_target_direction": shot["target_direction"] if shot else None,
            "shot_release_x": round(shot["release_x"], 2) if shot else None,
            "shot_seconds_after_start": round(shot["seconds_after_start"], 2) if shot else None,
            "drop_reason": None,
        }
        events, event_main, event_last = run_events(frames, run)
        row.update({   # 3d-0: recorded after every decision above; changes nothing else
            "frame_start": int(run.start), "frame_end": int(run.end),
            "timestamp_start_ms": int(frames.timestamp_ms[run.start]),
            "timestamp_end_ms": int(frames.timestamp_ms[run.end - 1]),
            "event_ids": ";".join(map(str, events)), "event_id_max_overlap": event_main,
            "event_id_at_end": event_last,
        })

        reason = None
        built = None
        if duration_s < cfg["fragment_below_s"]:
            reason = FRAGMENT
        elif np.isnan(idx_slice).mean() > cfg["max_null_shot_clock_ratio"]:
            reason = SHOT_CLOCK_OFF
        elif frames.complete[run.start:run.end].sum() < cfg["min_T"]:
            reason = TOO_FEW_COMPLETE
        elif not trusted:
            reason = LOW_CONTROL
        elif direction is None:
            reason = NO_DIRECTION
        else:
            built, reason = build_tensor(frames, run, team, cfg)
            if built is not None:
                length = built["trajectory"].shape[0]
                row["T"], row["interp_ratio"] = length, round(built["interp_ratio"], 4)
                normalized = flip_court(built["trajectory"], direction, COURT_LENGTH_FT)
                frontcourt = (normalized[:, 10, 0] > HALF_COURT_X).sum()
                if length < cfg["min_T"]:
                    reason = TOO_SHORT
                elif length > cfg["max_T"]:
                    reason = TOO_LONG
                elif frontcourt < cfg["min_frontcourt_frames"]:
                    reason = NO_FRONTCOURT
                else:
                    possessions.append(Possession(
                        possession_id=row["possession_id"],
                        game_id=frames.game_id,
                        trajectory=normalized.astype(np.float32),
                        label=None,
                        label_source=LabelSource.unlabeled,
                        context=None,
                        meta={
                            "quarter": quarter,
                            "team_possession_id": row["team_possession_id"],
                            "game_clock_start": row["game_clock_start"],
                            "shot_clock_start": row["shot_clock_start"],
                            "offense_team": team,
                            "player_ids": built["player_ids"].tolist(),
                            "ball_z": built["ball_z"].astype(np.float32),
                            "event_ids": events,
                        },
                    ))
        row["drop_reason"] = reason
        rows.append(row)

    audit = {
        "game_id": frames.game_id,
        "n_moments": frames.n_moments,
        "n_frames": frames.n_frames,
        "complete_ratio": frames.complete_ratio,
        "n_conflicts": frames.n_conflicts,
        "live_frame_ratio": float(sum(r.end - r.start for r in runs) / max(frames.n_frames, 1)),
        "shot_clock_null_ratio": float(np.isnan(frames.shot_clock).mean()) if frames.n_frames else 1.0,
        "game_seconds": sum(720 if q <= 4 else 300 for q in np.unique(frames.quarter).tolist()),
        "directions": {f"{t}_{q}": d for (t, q), d in directions.items()},
        "independent_directions": {f"{t}_{q}": d for (t, q), d in independent.items()},
        **event_alignment(frames, runs, cfg["event_tolerance_ms"], cfg["event_shift_ms"]),
    }
    return possessions, rows, audit
