"""Tests for the Phase 3.4b pipeline, on small made-up SportVU games."""

import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from smartcoach.config import load_config
from smartcoach.data import possession as possession_module
from smartcoach.data import sportvu as sportvu_module
from smartcoach.data.dataset import UNLABELED, RealPossessionDataset, collate_fn
from smartcoach.data.possession import (
    INTERP_GAP, INTERP_RATIO, Run, build_tensor, find_last_shot, find_shot_clock_resets, process_game,
    resolve_directions, segment_runs,
)
from smartcoach.data.sportvu import parse_entities, parse_game, parse_game_dict
from smartcoach.schema import LabelSource

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "possession.yaml")["possession"]
TEAM_A, TEAM_B = 100, 200
# Ids deliberately not ascending, so sorting is visible
PLAYERS_A = [15, 11, 14, 12, 13]
PLAYERS_B = [25, 21, 24, 22, 23]


def make_moment(quarter, timestamp, game_clock, shot_clock, ball_xy, holder_team, ball_z=4.0):
    """One moment: ball at ball_xy, the lowest id of holder_team on the ball, others well apart."""
    entities = [[-1, -1, ball_xy[0], ball_xy[1], ball_z]]
    for team, ids, base_y in ((TEAM_A, PLAYERS_A, 5.0), (TEAM_B, PLAYERS_B, 30.0)):
        for slot, pid in enumerate(ids):
            xy = (float(pid), base_y + slot * 3.0)
            if team == holder_team and pid == min(ids):
                xy = (ball_xy[0] + 0.5, ball_xy[1])
            entities.append([team, pid, xy[0], xy[1], 0.0])
    return [quarter, timestamp, game_clock, shot_clock, None, entities]


def make_period(start_ts, game_clock, seconds, holder_team, ball_x, quarter=1, shot_clock=24.0):
    """A live period at 25 fps with both clocks running."""
    return [
        make_moment(quarter, start_ts + i * 40, game_clock - i * 0.04, shot_clock - i * 0.04,
                    (ball_x, 25.0), holder_team)
        for i in range(int(seconds * 25))
    ]


def make_game(moments, game_id="0029900001"):
    return {"gameid": game_id, "gamedate": "2015-11-01", "events": [{"eventId": "1", "moments": moments}]}


def two_possessions():
    """A attacks the high-x rim for 8 s, then B attacks the low-x rim for 8 s."""
    return make_game(make_period(0, 700.0, 8, TEAM_A, 80.0) + make_period(8000, 692.0, 8, TEAM_B, 15.0))


# Parser


def test_parser_reads_file_and_dedups_frames_across_events(tmp_path):
    moments = make_period(0, 700.0, 2, TEAM_A, 80.0)
    game = {"gameid": "0029900001", "gamedate": "2015-11-01", "events": [
        {"eventId": "1", "moments": moments}, {"eventId": "2", "moments": moments[10:]},
    ]}
    path = tmp_path / "game.json"
    path.write_text(json.dumps(game), encoding="utf-8")
    frames = parse_game(path)
    assert frames.game_id == "0029900001"
    assert frames.n_moments == 90 and frames.n_frames == 50 and frames.n_conflicts == 0
    assert frames.complete.all() and frames.complete_ratio == 1.0
    assert np.all(np.diff(frames.timestamp_ms) > 0)
    assert frames.ball[0].tolist() == [80.0, 25.0, 4.0]
    assert frames.event_ids.tolist() == [1, 2]


def test_parser_keeps_null_clock_as_nan_and_counts_conflicts():
    a = make_moment(1, 0, 700.0, None, (80.0, 25.0), TEAM_A)
    b = make_moment(1, 0, 700.0, None, (81.0, 25.0), TEAM_A)
    frames = parse_game_dict(make_game([a, b]))
    assert np.isnan(frames.shot_clock[0])
    assert frames.n_frames == 1 and frames.n_conflicts == 1
    assert frames.ball[0, 0] == 80.0


@pytest.mark.parametrize("change", ["no_ball", "missing_player", "six_vs_four", "duplicate_player"])
def test_parser_flags_incomplete_frames(change):
    entities = make_moment(1, 0, 700.0, 24.0, (80.0, 25.0), TEAM_A)[5]
    if change == "no_ball":
        entities = entities[1:]
    elif change == "missing_player":
        entities = entities[:-1]
    elif change == "six_vs_four":
        entities[-1][0] = TEAM_A
    else:
        entities[-1][1] = entities[-2][1]
    assert parse_entities(entities)[4] is False


def test_parser_sorts_players_whatever_the_json_order():
    entities = make_moment(1, 0, 700.0, 24.0, (80.0, 25.0), TEAM_A)[5]
    _, teams, ids, xy, complete = parse_entities(entities)
    assert complete
    assert ids.tolist() == sorted(PLAYERS_A) + sorted(PLAYERS_B)
    assert teams.tolist() == [TEAM_A] * 5 + [TEAM_B] * 5
    _, _, ids_r, xy_r, _ = parse_entities(list(reversed(entities)))
    assert ids_r.tolist() == ids.tolist()
    assert np.array_equal(xy_r, xy)


# Possession splitting


def test_split_cuts_at_shot_clock_reset():
    frames = parse_game_dict(two_possessions())
    runs = segment_runs(frames, CFG)
    assert len(runs) == 2
    assert frames.timestamp_ms[runs[1].start] == pytest.approx(8000, abs=80)


def test_short_shot_clock_glitch_is_not_a_reset():
    clock = 20.0 - np.arange(200) * 0.04
    clock[100:103] += 2.0
    assert len(find_shot_clock_resets(clock, CFG)) == 0
    clock = 20.0 - np.arange(200) * 0.04
    clock[100:] = 24.0 - np.arange(100) * 0.04
    assert len(find_shot_clock_resets(clock, CFG)) == 1


def test_split_cuts_at_quarter_and_dead_ball():
    quarter_change = make_game(
        make_period(0, 8.0 + 30, 8, TEAM_A, 80.0) + make_period(9000, 700.0, 8, TEAM_A, 15.0, quarter=2, shot_clock=16.0)
    )
    assert len(segment_runs(parse_game_dict(quarter_change), CFG)) == 2
    first = make_period(0, 700.0, 6, TEAM_A, 80.0, shot_clock=20.0)
    frozen = [make_moment(1, 6000 + i * 40, 694.0, 14.0, (80.0, 25.0), TEAM_A) for i in range(100)]
    second = make_period(10000, 694.0, 6, TEAM_A, 80.0, shot_clock=14.0)
    assert len(segment_runs(parse_game_dict(make_game(first + frozen + second)), CFG)) == 2


def test_whole_second_shot_clock_is_still_running():
    moments = make_period(0, 700.0, 8, TEAM_A, 80.0)
    for moment in moments:
        moment[3] = float(int(moment[3]))
    runs = segment_runs(parse_game_dict(make_game(moments)), CFG)
    assert len(runs) == 1 and runs[0].end - runs[0].start >= 190


def test_reset_keeps_frames_on_both_sides():
    frames = parse_game_dict(two_possessions())
    runs = segment_runs(frames, CFG)
    assert frames.timestamp_ms[runs[0].end - 1] == pytest.approx(7960, abs=40)


def test_null_shot_clock_mid_quarter_is_not_live():
    moments = [make_moment(1, i * 40, 700.0 - i * 0.04, None, (80.0, 25.0), TEAM_A) for i in range(200)]
    assert segment_runs(parse_game_dict(make_game(moments)), CFG) == []


def test_shot_clock_off_stretch_does_not_join_running_period():
    running = make_period(0, 30.0, 6, TEAM_A, 80.0, shot_clock=10.0)
    off = [make_moment(1, 6000 + i * 40, 24.0 - i * 0.04, None, (80.0, 25.0), TEAM_B) for i in range(200)]
    possessions, rows, _ = process_game(parse_game_dict(make_game(running + off)), CFG)
    assert [r["drop_reason"] for r in rows if r["duration_s"] > 1] [-1] == "shot_clock_off"
    assert len(rows) >= 2


def test_opposite_baskets_are_pooled_per_quarter():
    votes = [(1, TEAM_A, 1), (1, TEAM_A, 1), (1, TEAM_A, -1), (1, TEAM_B, -1)]
    directions, independent = resolve_directions(votes)
    assert directions == {(TEAM_A, 1): 1, (TEAM_B, 1): -1}
    assert independent == {(TEAM_A, 1): 1, (TEAM_B, 1): -1}


def test_last_shot_finds_targeted_rim_and_release():
    moments = make_period(0, 700.0, 8, TEAM_A, 70.0)
    # The ball rises from x = 70 and reaches the high-x rim at the end
    for i, moment in enumerate(moments[-25:]):
        moment[5][0][2:5] = [70.0 + i * 0.75, 25.0, 4.0 + i * 0.3]
    frames = parse_game_dict(make_game(moments))
    shot = find_last_shot(frames, Run(0, frames.n_frames), CFG)
    assert shot["target_direction"] == 1
    assert shot["release_x"] == pytest.approx(77.5)  # last frame at or below 7 ft
    assert shot["seconds_after_start"] > 7.0


# Tensor


def test_tensor_shape_offense_slots_and_normalized_direction():
    possessions, rows, _ = process_game(parse_game_dict(two_possessions()), CFG)
    assert len(possessions) == 2
    for p in possessions:
        assert p.trajectory.shape[1:] == (11, 2)
        assert 35 <= p.trajectory.shape[0] <= 41  # 8 s at 5 fps, less the reset boundary
        assert p.label is None and p.label_source == LabelSource.unlabeled
        # Both teams end up attacking towards high x
        assert (p.trajectory[:, 10, 0] > 47).all()
    assert possessions[0].meta["offense_team"] == TEAM_A
    assert possessions[0].meta["player_ids"] == sorted(PLAYERS_A) + sorted(PLAYERS_B)
    assert possessions[1].meta["offense_team"] == TEAM_B
    # 0-4 is the team on offense, whichever team_id sorts first
    assert possessions[1].meta["player_ids"] == sorted(PLAYERS_B) + sorted(PLAYERS_A)
    assert rows[0]["attack_direction_source"] == 1 and rows[1]["attack_direction_source"] == -1
    # The handler (lowest id of the offense) is next to the ball, in slot 0
    for p in possessions:
        gap = np.linalg.norm(p.trajectory[:, 0] - p.trajectory[:, 10], axis=1)
        assert (gap < 1.0).all()


def test_player_order_does_not_depend_on_json_order():
    game = two_possessions()
    shuffled = json.loads(json.dumps(game))
    rng = np.random.default_rng(0)
    for moment in shuffled["events"][0]["moments"]:
        rng.shuffle(moment[5])
    original, _, _ = process_game(parse_game_dict(game), CFG)
    other, _, _ = process_game(parse_game_dict(shuffled), CFG)
    for a, b in zip(original, other):
        assert np.array_equal(a.trajectory, b.trajectory)


def frames_with_hole(hole_frames, seconds=8):
    """A 25 fps run where hole_frames frames in the middle lack the ball."""
    moments = make_period(0, 700.0, seconds, TEAM_A, 80.0)
    # The ball moves linearly so that interpolation is checkable
    for i, moment in enumerate(moments):
        moment[5][0][2] = 60.0 + i * 0.1
    start = len(moments) // 2
    for moment in moments[start:start + hole_frames]:
        moment[5] = moment[5][1:]
    return parse_game_dict(make_game(moments))


def test_interpolation_fills_gap_within_threshold():
    frames = frames_with_hole(8)  # 360 ms between usable frames
    built, reason = build_tensor(frames, Run(0, frames.n_frames), TEAM_A, CFG)
    assert reason is None
    assert 0 < built["interp_ratio"] <= CFG["max_interp_ratio"]
    assert not np.isnan(built["trajectory"]).any()
    # Linear truth is 60 + 0.1 ft per 40 ms
    expected = 60.0 + np.arange(built["trajectory"].shape[0]) * 200 / 40 * 0.1
    # Grid points beside the hole snap to a frame up to 40 ms away, one 0.1 ft step off
    assert np.allclose(built["trajectory"][:, 10, 0], expected, rtol=0, atol=0.1 + 1e-6)
    inside = expected.searchsorted(60.0 + frames.n_frames * 0.1 / 2 + 0.2)
    assert built["trajectory"][inside, 10, 0] == pytest.approx(expected[inside])


def test_interpolation_refuses_gap_over_threshold():
    frames = frames_with_hole(int(CFG["max_interp_gap_ms"] / 40) + 2)
    built, reason = build_tensor(frames, Run(0, frames.n_frames), TEAM_A, CFG)
    assert built is None and reason == INTERP_GAP


def test_interpolation_refuses_ratio_over_threshold():
    moments = make_period(0, 700.0, 8, TEAM_A, 80.0)
    # Many short holes, each within the gap limit, together above the ratio limit
    for i in range(0, len(moments) - 25, 25):
        for moment in moments[i + 5:i + 12]:
            moment[5] = moment[5][1:]
    frames = parse_game_dict(make_game(moments))
    built, reason = build_tensor(frames, Run(0, frames.n_frames), TEAM_A, CFG)
    assert built is None and reason == INTERP_RATIO


def test_process_game_records_drop_reason_for_large_gap():
    moments = make_period(0, 700.0, 8, TEAM_A, 80.0) + make_period(8000, 692.0, 8, TEAM_B, 15.0)
    for moment in moments[50:90]:
        moment[5] = moment[5][1:]
    possessions, rows, _ = process_game(parse_game_dict(make_game(moments)), CFG)
    assert [r["drop_reason"] for r in rows] == [INTERP_GAP, None]
    assert len(possessions) == 1


# No meta, no Stage 1


def test_pipeline_does_not_read_meta_or_stage1():
    for module in (possession_module, sportvu_module):
        source = inspect.getsource(module)
        code = "\n".join(line for line in source.splitlines() if "meta field" not in line)
        assert ".meta" not in code
        for stage1 in ("tracking_data_clean", "possession_summary", "tactic_suggestions", "sequences_raw"):
            assert stage1 not in source
    # Possessions carry no stored direction at all
    possessions, _, _ = process_game(parse_game_dict(two_possessions()), CFG)
    assert all("attack_direction" not in p.meta for p in possessions)


def test_real_dataset_ignores_attack_direction_in_meta():
    possessions, _, _ = process_game(parse_game_dict(two_possessions()), CFG)
    clean = RealPossessionDataset(possessions)[0][0].clone()
    possessions[0].meta["attack_direction"] = -1
    assert torch.equal(RealPossessionDataset(possessions)[0][0], clean)


def test_real_dataset_collates_unlabeled_with_unknown_context(tmp_path):
    possessions, _, _ = process_game(parse_game_dict(two_possessions()), CFG)
    path = tmp_path / "p.pkl"
    import pickle
    path.write_bytes(pickle.dumps(possessions))
    dataset = RealPossessionDataset.from_pickle(path)
    x, y, lengths, mask, context = collate_fn([dataset[0], dataset[1]])
    assert x.shape[0] == 2 and x.shape[2:] == (11, 2)
    assert (y == UNLABELED).all()
    assert mask.sum().item() == lengths.sum().item()
    assert torch.isnan(context).all()
    assert x[0, :, :, 0].abs().max() <= 1.0


# Game selection


def load_extract_script():
    spec = importlib.util.spec_from_file_location("extract_real_games", ROOT / "scripts" / "extract_real_games.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_game_selection_is_deterministic_and_covers_teams_and_months():
    extract = load_extract_script()
    teams = [f"T{i:02d}" for i in range(8)]
    months = ["10", "11", "12", "01"]
    archives = []
    for m_i, month in enumerate(months):
        for a in range(8):
            away, home = teams[a], teams[(a + m_i + 1) % 8]
            year = 2016 if month == "01" else 2015
            archives.append({"file": f"{month}.01.{year}.{away}.at.{home}.7z", **extract.parse_archive_name(f"{month}.01.{year}.{away}.at.{home}.7z")})
    ordered = extract.select_games(archives, 8)
    assert ordered == extract.select_games(list(reversed(archives)), 8)
    chosen = ordered[:8]
    assert {t for a in chosen for t in (a["away"], a["home"])} == set(teams)
    assert {a["month"] for a in chosen} == {"2015-10", "2015-11", "2015-12", "2016-01"}


def test_archive_name_parser_handles_prefix():
    extract = load_extract_script()
    parsed = extract.parse_archive_name("2016.NBA.Raw.SportVU.Game.Logs12.05.2015.BOS.at.SAS.7z")
    assert parsed == {"date": "2015-12-05", "month": "2015-12", "away": "BOS", "home": "SAS"}


def test_run_events_overlap_main_and_end():
    """3d-0: eventIds overlapping a run; recording only."""
    from types import SimpleNamespace

    from smartcoach.data.possession import Run, run_events
    frames = SimpleNamespace(
        timestamp_ms=np.arange(0, 10000, 40),
        event_ids=np.array([1, 2, 3, 4]),
        event_start_ms=np.array([0, 3000, 3500, 9000]),
        event_end_ms=np.array([3200, 6000, 8000, 12000]),
    )
    run = Run(75, 175)          # 3000 .. 6960 ms
    ids, main, last = run_events(frames, run)
    assert ids == [1, 2, 3]
    assert main == 3            # 3500-6960 overlaps longest
    assert last == 3            # only event 3 covers 6960
    assert run_events(SimpleNamespace(timestamp_ms=frames.timestamp_ms, event_ids=np.array([]),
                                      event_start_ms=np.array([]), event_end_ms=np.array([])), run) == ([], None, None)
