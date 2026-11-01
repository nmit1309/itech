"""
Geometric weak labeler for real possessions.

Input is a normalized trajectory [T, 11, 2] in feet: 0-4 offense, 5-9 defense, 10 ball,
offense attacking towards increasing x. Thresholds live in configs/labeling.yaml.
T is never a rule input; meta is never read. A tie, a small margin or no fired rule gives
"ambiguous", so no class wins by dictionary order or by default.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT, LabelSource, TACTIC_CLASSES

AMBIGUOUS = "ambiguous"
WEAK_LABELS = [*TACTIC_CLASSES, AMBIGUOUS]
BALL = 10
OFFENSE = slice(0, 5)
DEFENSE = slice(5, 10)
NO_HOLDER = -1


@dataclass
class RuleResult:
    """Outcome of one rule: strength in [0, 1] when fired, and the numbers behind it."""
    fired: bool
    strength: float = 0.0
    reasons: List[str] = field(default_factory=list)
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class WeakLabel:
    label: str
    scores: Dict[str, float]
    margin: float
    reasons: List[str]
    diagnostics: Dict[str, float]
    label_source: str = LabelSource.weak.value


def _ramp(value: float, low: float, high: float) -> float:
    """0 at low, 1 at high, linear between; high may be below low."""
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def _runs(values: np.ndarray) -> List[tuple]:
    """Stretches of equal values as (start, end, value), end exclusive."""
    if len(values) == 0:
        return []
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, len(values)]
    return [(int(s), int(e), values[s]) for s, e in zip(starts, ends)]


def _rim_distance(points: np.ndarray, cfg: dict) -> np.ndarray:
    rim = np.array([COURT_LENGTH_FT - cfg["rim_offset_ft"], COURT_WIDTH_FT / 2])
    return np.linalg.norm(points - rim, axis=-1)


def holder_track(trajectory: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Offensive player (0-4) with the ball at each frame, NO_HOLDER while it is loose.
    Contacts shorter than min_hold_s are dropped, then a loose stretch between two
    contacts of one player is filled, as that is a dribble rather than a pass.
    """
    distance = np.linalg.norm(trajectory[:, OFFENSE] - trajectory[:, BALL, None], axis=-1)
    holder = distance.argmin(axis=1)
    holder[distance.min(axis=1) > cfg["holder"]["max_distance_ft"]] = NO_HOLDER

    min_frames = cfg["holder"]["min_hold_s"] * cfg["fps"]
    for start, end, value in _runs(holder):
        if value != NO_HOLDER and end - start < min_frames:
            holder[start:end] = NO_HOLDER

    runs = _runs(holder)
    for i, (start, end, value) in enumerate(runs):
        if value == NO_HOLDER and 0 < i < len(runs) - 1 and runs[i - 1][2] == runs[i + 1][2]:
            holder[start:end] = runs[i - 1][2]
    return holder


def count_passes(holder: np.ndarray) -> int:
    """Changes of holder, ignoring loose stretches."""
    known = holder[holder != NO_HOLDER]
    return int((known[1:] != known[:-1]).sum())


def off_ball_speeds(trajectory: np.ndarray, holder: np.ndarray, cfg: dict) -> np.ndarray:
    """Mean speed of each offensive player over the frames without the ball, NaN when always on it."""
    speed = np.linalg.norm(np.diff(trajectory[:, OFFENSE], axis=0), axis=-1) * cfg["fps"]
    means = np.full(5, np.nan)
    for player in range(5):
        off_ball = holder[1:] != player
        if off_ball.any():
            means[player] = speed[off_ball, player].mean()
    return means


def screen_intervals(trajectory: np.ndarray, holder: np.ndarray, cfg: dict) -> List[dict]:
    """
    Stretches of at least min_screen_s where an off-ball offensive player stands close to
    the handler and close to the handler's defender (the nearest defender, if near enough).
    """
    rule = cfg["pick_and_roll"]
    frames = np.flatnonzero(holder != NO_HOLDER)
    intervals: List[dict] = []
    if len(frames) == 0:
        return intervals
    handler_xy = trajectory[frames, holder[frames]]
    to_defenders = np.linalg.norm(trajectory[frames][:, DEFENSE] - handler_xy[:, None], axis=-1)
    on_ball = to_defenders.argmin(axis=1)
    guarded = to_defenders.min(axis=1) <= rule["on_ball_max_ft"]
    defender_xy = trajectory[frames, 5 + on_ball]

    min_frames = rule["min_screen_s"] * cfg["fps"]
    for screener in range(5):
        xy = trajectory[frames, screener]
        close = (
            (holder[frames] != screener)
            & guarded
            & (np.linalg.norm(xy - handler_xy, axis=-1) <= rule["screener_holder_max_ft"])
            & (np.linalg.norm(xy - defender_xy, axis=-1) <= rule["screener_defender_max_ft"])
        )
        contact = np.zeros(len(holder), dtype=bool)
        contact[frames[close]] = True
        for start, end, value in _runs(contact):
            if not value:
                continue
            # One handler per interval: a pass ends the screen
            for sub_start, sub_end, handler in _runs(holder[start:end]):
                if sub_end - sub_start >= min_frames:
                    intervals.append({"screener": screener, "handler": int(handler),
                                      "start": start + sub_start, "end": start + sub_end})
    return intervals


def fast_break_rule(trajectory: np.ndarray, cfg: dict) -> RuleResult:
    """
    Ball starts in the backcourt and crosses half court early, with enough offensive players
    ahead of their matched defender at that moment. Defenders are matched to attackers by
    minimum total distance; "ahead" means closer to the rim. Duration is not an input.
    """
    rule = cfg["fast_break"]
    half = COURT_LENGTH_FT / 2
    ball_x = trajectory[:, BALL, 0]
    crossed = np.flatnonzero(ball_x > half)
    if ball_x[0] > half or len(crossed) == 0:
        return RuleResult(False, diagnostics={"cross_s": float("nan"), "n_ahead": float("nan")})
    cross = int(crossed[0])
    cross_s = cross / cfg["fps"]

    offense, defense = trajectory[cross, OFFENSE], trajectory[cross, DEFENSE]
    rows, cols = linear_sum_assignment(np.linalg.norm(offense[:, None] - defense[None], axis=-1))
    ahead = int((_rim_distance(offense[rows], cfg) < _rim_distance(defense[cols], cfg)).sum())
    diagnostics = {"cross_s": cross_s, "n_ahead": float(ahead)}

    if cross_s > rule["max_cross_s"] or ahead < rule["min_offense_ahead"]:
        return RuleResult(False, diagnostics=diagnostics)
    strength = float(np.mean([_ramp(cross_s, rule["max_cross_s"], 0.0), _ramp(ahead, rule["min_offense_ahead"], 5)]))
    return RuleResult(True, strength, [f"ball crossed half court at {cross_s:.1f} s with {ahead} attackers ahead"], diagnostics)


def pick_and_roll_rule(trajectory: np.ndarray, holder: np.ndarray, cfg: dict) -> RuleResult:
    """A screen interval followed by the screener moving to the rim (with allow_pop, or away from the handler)."""
    rule = cfg["pick_and_roll"]
    intervals = screen_intervals(trajectory, holder, cfg)
    window = int(rule["roll_window_s"] * cfg["fps"])
    best_roll, best = 0.0, None
    longest = 0.0
    for interval in intervals:
        length = (interval["end"] - interval["start"]) / cfg["fps"]
        longest = max(longest, length)
        last = interval["end"] - 1
        after = trajectory[last:last + window + 1]
        path = after[:, interval["screener"]]
        roll = float(_rim_distance(path[0], cfg) - _rim_distance(path, cfg).min())
        passes = roll >= rule["roll_min_ft"]
        kind = "roll"
        if not passes and rule["allow_pop"]:
            gaps = np.linalg.norm(path - after[:, interval["handler"]], axis=-1)
            passes = float(gaps.max() - gaps[0]) >= rule["pop_min_ft"]
            kind = "pop"
        if passes and (best is None or roll > best_roll):
            best_roll, best = roll, (length, kind)
    diagnostics = {"max_screen_s": longest, "max_roll_ft": best_roll, "n_screens": float(len(intervals))}
    if best is None:
        return RuleResult(False, diagnostics=diagnostics)
    length, kind = best
    strength = float(np.mean([_ramp(length, rule["min_screen_s"], rule["saturation_screen_s"]),
                              _ramp(best_roll, rule["roll_min_ft"], rule["saturation_roll_ft"])]))
    return RuleResult(True, strength, [f"screen of {length:.1f} s then {kind} ({best_roll:.1f} ft towards the rim)"], diagnostics)


def isolation_rule(trajectory: np.ndarray, holder: np.ndarray, cfg: dict, n_screens: int) -> RuleResult:
    """One player holds the ball for most of the possession; the others are far and barely move; no screen."""
    rule = cfg["isolation"]
    holds = [(end - start, start, end, int(value)) for start, end, value in _runs(holder) if value != NO_HOLDER]
    empty = {"hold_share": 0.0, "far_share": 0.0, "off_ball_speed": float("nan")}
    if not holds:
        return RuleResult(False, diagnostics=empty)
    frames, start, end, player = max(holds, key=lambda h: (h[0], -h[1]))
    hold_share = frames / len(holder)

    others = [i for i in range(5) if i != player]
    gaps = np.linalg.norm(trajectory[start:end][:, others] - trajectory[start:end, player, None], axis=-1)
    far_share = float((gaps.min(axis=1) >= rule["far_min_ft"]).mean())
    speed = np.linalg.norm(np.diff(trajectory[start:end][:, others], axis=0), axis=-1) * cfg["fps"]
    off_ball_speed = float(speed.mean()) if speed.size else float("nan")
    diagnostics = {"hold_share": hold_share, "far_share": far_share, "off_ball_speed": off_ball_speed}

    limit = cfg["moving_speed_ft_s"]
    if (hold_share < rule["min_hold_share"] or far_share < rule["min_far_share"]
            or not off_ball_speed < limit or n_screens > 0):
        return RuleResult(False, diagnostics=diagnostics)
    strength = float(np.mean([_ramp(hold_share, rule["min_hold_share"], 1.0), _ramp(far_share, rule["min_far_share"], 1.0),
                              _ramp(off_ball_speed, limit, 0.0)]))
    reason = f"one player held {hold_share:.0%}, others far {far_share:.0%} of it at {off_ball_speed:.1f} ft/s, no screen"
    return RuleResult(True, strength, [reason], diagnostics)


def motion_rule(trajectory: np.ndarray, holder: np.ndarray, cfg: dict, others_fired: bool) -> RuleResult:
    """Several changes of holder and several moving off-ball players, when no other rule fired."""
    rule = cfg["motion_offense"]
    passes = count_passes(holder)
    speeds = off_ball_speeds(trajectory, holder, cfg)
    moving = int(np.nansum(speeds >= cfg["moving_speed_ft_s"]))
    diagnostics = {"n_passes": float(passes), "n_moving": float(moving)}
    if others_fired or passes < rule["min_passes"] or moving < rule["min_moving_players"]:
        return RuleResult(False, diagnostics=diagnostics)
    strength = float(np.mean([_ramp(passes, rule["min_passes"], rule["saturation_passes"]),
                              _ramp(moving, rule["min_moving_players"], 5)]))
    return RuleResult(True, strength, [f"{passes} passes and {moving} moving off-ball players"], diagnostics)


def decide(scores: Dict[str, float], min_margin: float) -> tuple:
    """Label and margin from class scores. A tie, a small margin or no fired rule is ambiguous."""
    ordered = sorted(scores.values(), reverse=True)
    margin = ordered[0] - ordered[1]
    if ordered[0] <= 0.0 or margin == 0.0 or margin < min_margin:
        return AMBIGUOUS, margin
    return max(scores, key=scores.get), margin


def label_possession(trajectory: np.ndarray, cfg: dict) -> WeakLabel:
    """Apply every rule to one trajectory; the result depends on the trajectory and cfg only."""
    xy = np.asarray(trajectory, dtype=np.float64)
    holder = holder_track(xy, cfg)
    break_rule = fast_break_rule(xy, cfg)
    screen_rule = pick_and_roll_rule(xy, holder, cfg)
    iso_rule = isolation_rule(xy, holder, cfg, int(screen_rule.diagnostics["n_screens"]))
    others_fired = break_rule.fired or screen_rule.fired or iso_rule.fired
    results = {
        "pick_and_roll": screen_rule,
        "isolation": iso_rule,
        "motion_offense": motion_rule(xy, holder, cfg, others_fired),
        "fast_break": break_rule,
    }
    base = cfg["scoring"]["fired_base_score"]
    scores = {name: base + (1 - base) * r.strength if r.fired else 0.0 for name, r in results.items()}
    label, margin = decide(scores, cfg["scoring"]["min_margin"])

    reasons = [f"{name}: {reason}" for name, r in results.items() for reason in r.reasons]
    if not reasons:
        reasons = ["no rule fired"]
    elif label == AMBIGUOUS:
        reasons.append(f"margin {margin:.3f} below {cfg['scoring']['min_margin']}")
    diagnostics = {f"{name}.{key}": value for name, r in results.items() for key, value in r.diagnostics.items()}
    return WeakLabel(label, scores, margin, reasons, diagnostics)


def label_table(possessions: Sequence, cfg: dict) -> pd.DataFrame:
    """One row per possession: label, class scores, margin, reasons and rule inputs."""
    rows = []
    for possession in possessions:
        weak = label_possession(possession.trajectory, cfg)
        rows.append({
            "possession_id": possession.possession_id,
            "game_id": possession.game_id,
            "T": possession.trajectory.shape[0],
            "label": weak.label,
            "label_source": weak.label_source,
            "margin": round(weak.margin, 6),
            **{f"score_{name}": round(value, 6) for name, value in weak.scores.items()},
            "reasons": " | ".join(weak.reasons),
            **{key: round(value, 6) for key, value in weak.diagnostics.items()},
        })
    return pd.DataFrame(rows)
