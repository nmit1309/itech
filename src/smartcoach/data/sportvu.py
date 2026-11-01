"""
Parser for original SportVU JSON game logs.

A moment is [quarter, timestamp_ms, game_clock, shot_clock, None, entities] and
an entity is [team_id, player_id, x, y, z]; the ball has team_id = player_id = -1.
The same moment appears under several events, so frames are deduplicated on
(quarter, timestamp_ms). Missing clocks stay NaN and are never filled here.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BALL_ID = -1
N_PLAYERS = 10
PLAYERS_PER_TEAM = 5


@dataclass
class GameFrames:
    """Unique frames of one game, sorted by (quarter, timestamp_ms)."""
    game_id: str
    game_date: str
    quarter: np.ndarray       # [N] int
    timestamp_ms: np.ndarray  # [N] int
    game_clock: np.ndarray    # [N] float, NaN when null
    shot_clock: np.ndarray    # [N] float, NaN when null
    ball: np.ndarray          # [N, 3] x, y, z; NaN when the ball is absent
    team_ids: np.ndarray      # [N, 10] int, -1 for an absent player
    player_ids: np.ndarray    # [N, 10] int, -1 for an absent player
    player_xy: np.ndarray     # [N, 10, 2] float, NaN for an absent player
    complete: np.ndarray      # [N] bool, True when 1 ball + 5 + 5 distinct players
    n_moments: int            # moments before deduplication
    n_conflicts: int          # duplicates whose content differs from the kept frame
    event_ids: np.ndarray     # [E] int
    event_start_ms: np.ndarray  # [E] first timestamp of each non-empty event
    event_end_ms: np.ndarray    # [E] last timestamp of each non-empty event

    @property
    def n_frames(self) -> int:
        return len(self.quarter)

    @property
    def complete_ratio(self) -> float:
        return float(self.complete.mean()) if self.n_frames else 0.0


def _float_or_nan(value) -> float:
    return float("nan") if value is None else float(value)


def parse_entities(entities: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Split a moment's entities into ball and players, players sorted by (team_id, player_id).
    A frame with anything but one ball and 5 + 5 distinct players is incomplete.
    """
    balls = [e for e in entities if e[1] == BALL_ID]
    players = sorted((e for e in entities if e[1] != BALL_ID), key=lambda e: (e[0], e[1]))

    ball = np.array(balls[0][2:5], dtype=np.float64) if len(balls) == 1 else np.full(3, np.nan)
    team_ids = np.full(N_PLAYERS, -1, dtype=np.int64)
    player_ids = np.full(N_PLAYERS, -1, dtype=np.int64)
    xy = np.full((N_PLAYERS, 2), np.nan)

    teams = [e[0] for e in players]
    complete = (
        len(balls) == 1
        and len(players) == N_PLAYERS
        and len({e[1] for e in players}) == N_PLAYERS
        and len(set(teams)) == 2
        and teams.count(teams[0]) == PLAYERS_PER_TEAM
    )
    for i, e in enumerate(players[:N_PLAYERS]):
        team_ids[i], player_ids[i], xy[i] = e[0], e[1], e[2:4]
    return ball, team_ids, player_ids, xy, complete


def parse_game_dict(game: dict) -> GameFrames:
    """Convert a decoded game JSON into deduplicated frame arrays."""
    seen: dict = {}
    n_moments = n_conflicts = 0
    event_ids, event_start, event_end = [], [], []

    for event in game["events"]:
        moments = event["moments"]
        if moments:
            stamps = [m[1] for m in moments]
            event_ids.append(int(event["eventId"]))
            event_start.append(min(stamps))
            event_end.append(max(stamps))
        for moment in moments:
            n_moments += 1
            key = (moment[0], moment[1])
            kept = seen.get(key)
            if kept is None:
                seen[key] = moment
            elif kept[5] != moment[5] or kept[2] != moment[2] or kept[3] != moment[3]:
                n_conflicts += 1

    keys = sorted(seen)
    n = len(keys)
    quarter = np.zeros(n, dtype=np.int64)
    timestamp = np.zeros(n, dtype=np.int64)
    game_clock = np.full(n, np.nan)
    shot_clock = np.full(n, np.nan)
    ball = np.full((n, 3), np.nan)
    team_ids = np.full((n, N_PLAYERS), -1, dtype=np.int64)
    player_ids = np.full((n, N_PLAYERS), -1, dtype=np.int64)
    player_xy = np.full((n, N_PLAYERS, 2), np.nan)
    complete = np.zeros(n, dtype=bool)

    for i, key in enumerate(keys):
        moment = seen[key]
        quarter[i], timestamp[i] = key
        game_clock[i] = _float_or_nan(moment[2])
        shot_clock[i] = _float_or_nan(moment[3])
        ball[i], team_ids[i], player_ids[i], player_xy[i], complete[i] = parse_entities(moment[5])

    return GameFrames(
        game_id=str(game["gameid"]),
        game_date=str(game.get("gamedate", "")),
        quarter=quarter,
        timestamp_ms=timestamp,
        game_clock=game_clock,
        shot_clock=shot_clock,
        ball=ball,
        team_ids=team_ids,
        player_ids=player_ids,
        player_xy=player_xy,
        complete=complete,
        n_moments=n_moments,
        n_conflicts=n_conflicts,
        event_ids=np.array(event_ids, dtype=np.int64),
        event_start_ms=np.array(event_start, dtype=np.int64),
        event_end_ms=np.array(event_end, dtype=np.int64),
    )


def parse_game(path: str | Path) -> GameFrames:
    """Read one game JSON file. The decoded JSON is released before returning."""
    with Path(path).open("r", encoding="utf-8") as f:
        game = json.load(f)
    return parse_game_dict(game)
