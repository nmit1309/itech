"""Tests for Phase 3.4c: rules on hand-built possessions, annotation pack, import, kappa, dataset flags."""

import copy
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from smartcoach.config import load_config
from smartcoach.data.dataset import (
    AMBIGUOUS as AMBIGUOUS_IDX, STATUS_AMBIGUOUS, STATUS_CLEAR, STATUS_UNLABELED, UNLABELED, RealPossessionDataset,
    apply_labels, check_game_split, split_by_game,
)
from smartcoach.labeling import weak as weak_module
from smartcoach.labeling.annotation import (
    AnnotationError, annotation_sheet, annotator_sheet, assign_ids_and_annotators, build_manual_set, cohen_kappa,
    fleiss_kappa, key_table, read_annotator_file, select_sample,
)
from smartcoach.labeling.report import compare_weak_to_manual, eta_squared
from smartcoach.labeling.weak import (
    AMBIGUOUS, NO_HOLDER, count_passes, decide, fast_break_rule, holder_track, isolation_rule, label_possession,
    label_table, motion_rule, pick_and_roll_rule, screen_intervals,
)
from smartcoach.schema import LabelSource, Possession, TACTIC_CLASSES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs" / "labeling.yaml")
FPS = CONFIG["fps"]
RIM = (88.75, 25.0)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def still_scene(n_frames):
    """Half court set: everyone far apart and still, handler 0 with the ball, nobody near anybody else."""
    offense = np.array([[60.0, 25.0], [75.0, 5.0], [75.0, 45.0], [85.0, 8.0], [85.0, 42.0]])
    # Defenders sit beside their man, on the rim side, but the handler's defender is close
    defense = offense + np.array([2.0, 0.0])
    defense[0] = offense[0] + np.array([3.0, 0.0])
    scene = np.zeros((n_frames, 11, 2))
    scene[:, :5] = offense
    scene[:, 5:10] = defense
    scene[:, 10] = offense[0] + np.array([0.5, 0.0])
    return scene


def move(scene, entity, start, end, target):
    """Move an entity in a straight line to target between two frames, and hold it there."""
    origin = scene[start, entity].copy()
    steps = np.linspace(0.0, 1.0, end - start)[:, None]
    scene[start:end, entity] = origin + (np.asarray(target) - origin) * steps
    scene[end:, entity] = target
    return scene


def jitter_off_ball(scene, speed_ft_s, seed=0):
    """Make players 1-4 run back and forth at about speed_ft_s, in place."""
    rng = np.random.default_rng(seed)
    step = speed_ft_s / FPS
    for player in range(1, 5):
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        sign = np.where(np.arange(len(scene)) % 4 < 2, 1.0, -1.0)
        scene[:, player] += np.cumsum(sign[:, None] * direction * step, axis=0)
        scene[:, player + 5] += np.cumsum(sign[:, None] * direction * step, axis=0)
    return scene


def fast_break_scene(cross_frame=10, n_ahead=3, n_frames=30):
    """Ball runs from x=30 past half court at cross_frame, with n_ahead attackers past their defender."""
    scene = np.zeros((n_frames, 11, 2))
    ys = [25.0, 10.0, 40.0, 5.0, 45.0]
    for i in range(5):
        ahead = i < n_ahead
        scene[:, i, 0] = 55.0 if ahead else 30.0
        scene[:, i, 1] = ys[i]
        scene[:, i + 5, 0] = 50.0 if ahead else 40.0
        scene[:, i + 5, 1] = ys[i]
    speed = (47.5 - 30.0) / cross_frame
    scene[:, 0, 0] = 30.0 + speed * np.arange(n_frames)
    scene[:, 5, 0] = scene[:, 0, 0] - 3.0
    scene[:, 10] = scene[:, 0]
    scene[:, 10, 1] += 0.5
    # Off-ball players are running, at 8 ft/s; standing still would also read as isolation
    scene[:, 1:5, 1] += 1.6 * (np.arange(n_frames)[:, None] % 2)
    return scene


def screen_scene(roll_to_rim=True, screen_frames=5, n_frames=40):
    """Player 1 comes next to the handler and his defender for screen_frames, then rolls or stays."""
    scene = still_scene(n_frames)
    scene[:, 1] = [60.0, 29.0]  # 4 ft from the handler
    scene[:, 6] = [75.0, 45.0]  # his defender stays away, so only the screen makes contact
    scene[:12, 1] = [75.0, 5.0]  # arrives at frame 12
    end = 12 + screen_frames
    if roll_to_rim:
        scene = move(scene, 1, end, end + 8, RIM)
    else:
        scene = move(scene, 1, end, end + 8, [48.0, 35.0])  # steps away from the rim
    return scene


def isolation_scene(n_frames=40):
    """Handler keeps the ball the whole time; the four others stand far away."""
    return still_scene(n_frames)


def motion_scene(n_passes=4, n_frames=60, speed=8.0):
    """The ball goes around the perimeter while off-ball players keep moving."""
    scene = jitter_off_ball(still_scene(n_frames), speed)
    length = n_frames // (n_passes + 1)
    for i in range(n_passes + 1):
        holder = i % 5
        scene[i * length:(i + 1) * length, 10] = scene[i * length:(i + 1) * length, holder] + 0.5
    scene[(n_passes + 1) * length:, 10] = scene[(n_passes + 1) * length:, n_passes % 5] + 0.5
    # The handler stays put when off the ball too little to matter; the players are spread, so no screen
    return scene


# Fast break


@pytest.mark.parametrize("cross,ahead", [(10, 3), (15, 2)])
def test_fast_break_fires(cross, ahead):
    result = fast_break_rule(fast_break_scene(cross, ahead), CONFIG)
    assert result.fired
    assert result.diagnostics["cross_s"] == pytest.approx(cross / FPS)
    assert result.diagnostics["n_ahead"] == ahead
    assert label_possession(fast_break_scene(cross, ahead), CONFIG).label == "fast_break"


def test_fast_break_needs_attackers_ahead():
    result = fast_break_rule(fast_break_scene(10, 1), CONFIG)
    assert not result.fired and result.diagnostics["n_ahead"] == 1


def test_fast_break_needs_early_crossing():
    assert not fast_break_rule(fast_break_scene(cross_frame=25, n_ahead=3), CONFIG).fired


def test_fast_break_needs_start_in_backcourt():
    assert not fast_break_rule(still_scene(30), CONFIG).fired


def test_short_possession_alone_is_not_a_fast_break():
    """T is not a condition: a 2 s half court possession stays out of fast_break."""
    weak = label_possession(still_scene(10), CONFIG)
    assert weak.scores["fast_break"] == 0.0 and weak.label != "fast_break"


def test_weak_module_never_reads_meta_or_stage1():
    source = inspect.getsource(weak_module)
    assert ".meta" not in source and "attack_direction" not in source
    for name in ("duration", "tactic_suggestions", "possession_summary"):
        assert name not in source


# Pick and roll


@pytest.mark.parametrize("frames", [5, 10])
def test_pick_and_roll_fires(frames):
    scene = screen_scene(True, frames)
    holder = holder_track(scene, CONFIG)
    result = pick_and_roll_rule(scene, holder, CONFIG)
    assert result.fired
    # Contact lasts a little longer than the set frames: the roll starts from inside 6 ft
    assert frames / FPS <= result.diagnostics["max_screen_s"] <= (frames + 3) / FPS
    assert result.diagnostics["max_roll_ft"] >= CONFIG["pick_and_roll"]["roll_min_ft"]
    assert label_possession(scene, CONFIG).label == "pick_and_roll"


def test_screen_without_roll_is_not_pick_and_roll():
    scene = screen_scene(False)
    holder = holder_track(scene, CONFIG)
    assert len(screen_intervals(scene, holder, CONFIG)) == 1
    assert not pick_and_roll_rule(scene, holder, CONFIG).fired


def test_contact_shorter_than_threshold_is_no_screen():
    scene = screen_scene(True, screen_frames=2)
    scene[14:, 1] = [75.0, 5.0]  # gone right after 2 frames (0.4 s)
    holder = holder_track(scene, CONFIG)
    assert screen_intervals(scene, holder, CONFIG) == []
    assert not pick_and_roll_rule(scene, holder, CONFIG).fired


def test_pop_counts_only_under_option_b():
    scene = screen_scene(False, n_frames=40)
    # After the screen the screener steps out, away from the handler and away from the rim
    scene[:, 1] = [60.0, 29.0]
    scene[:12, 1] = [75.0, 5.0]
    scene = move(scene, 1, 17, 25, [50.0, 40.0])
    holder = holder_track(scene, CONFIG)
    assert not pick_and_roll_rule(scene, holder, CONFIG).fired
    option_b = copy.deepcopy(CONFIG)
    option_b["pick_and_roll"]["allow_pop"] = True
    assert pick_and_roll_rule(scene, holder, option_b).fired


# Isolation


@pytest.mark.parametrize("n_frames", [30, 60])
def test_isolation_fires(n_frames):
    scene = isolation_scene(n_frames)
    result = isolation_rule(scene, holder_track(scene, CONFIG), CONFIG, n_screens=0)
    assert result.fired
    assert result.diagnostics["hold_share"] == 1.0 and result.diagnostics["far_share"] == 1.0
    assert label_possession(scene, CONFIG).label == "isolation"


def test_isolation_refuses_a_screen():
    scene = isolation_scene(40)
    assert not isolation_rule(scene, holder_track(scene, CONFIG), CONFIG, n_screens=1).fired


def test_isolation_refuses_near_teammate():
    scene = isolation_scene(40)
    scene[:, 3] = [66.0, 25.0]
    scene[:, 8] = [85.0, 42.0]
    result = isolation_rule(scene, holder_track(scene, CONFIG), CONFIG, n_screens=0)
    assert not result.fired and result.diagnostics["far_share"] == 0.0


def test_isolation_refuses_moving_teammates():
    scene = jitter_off_ball(isolation_scene(40), 9.0)
    result = isolation_rule(scene, holder_track(scene, CONFIG), CONFIG, n_screens=0)
    assert not result.fired and result.diagnostics["off_ball_speed"] > CONFIG["moving_speed_ft_s"]


# Motion


@pytest.mark.parametrize("n_passes", [3, 6])
def test_motion_fires(n_passes):
    scene = motion_scene(n_passes, n_frames=70)
    holder = holder_track(scene, CONFIG)
    assert count_passes(holder) == n_passes
    result = motion_rule(scene, holder, CONFIG, others_fired=False)
    assert result.fired
    assert label_possession(scene, CONFIG).label == "motion_offense"


def test_motion_needs_passes():
    scene = motion_scene(1, n_frames=70)
    assert not motion_rule(scene, holder_track(scene, CONFIG), CONFIG, others_fired=False).fired


def test_motion_needs_moving_players():
    scene = motion_scene(4, n_frames=70, speed=0.0)
    assert not motion_rule(scene, holder_track(scene, CONFIG), CONFIG, others_fired=False).fired


def test_motion_never_fires_with_another_rule():
    scene = motion_scene(4, n_frames=70)
    assert not motion_rule(scene, holder_track(scene, CONFIG), CONFIG, others_fired=True).fired


# Holder


def test_holder_flicker_is_not_a_pass():
    scene = still_scene(30)
    scene[10:12, 10] = scene[10:12, 1] + 0.5
    holder = holder_track(scene, CONFIG)
    assert count_passes(holder) == 0 and set(holder.tolist()) == {0}


def test_ball_in_flight_has_no_holder_and_counts_one_pass():
    scene = still_scene(30)
    scene[:10, 10] = scene[:10, 0] + 0.5
    scene[10:15, 10] = [68.0, 15.0]
    scene[15:, 10] = scene[15:, 1] + 0.5
    holder = holder_track(scene, CONFIG)
    assert (holder[10:15] == NO_HOLDER).all()
    assert holder[0] == 0 and holder[-1] == 1 and count_passes(holder) == 1


# Decision: no dict order, no default class


def test_tie_is_ambiguous_whatever_the_order():
    scores = {"pick_and_roll": 0.7, "isolation": 0.0, "motion_offense": 0.0, "fast_break": 0.7}
    assert decide(scores, 0.1) == (AMBIGUOUS, 0.0)
    assert decide(dict(reversed(list(scores.items()))), 0.1) == (AMBIGUOUS, 0.0)
    assert decide(scores, 0.0) == (AMBIGUOUS, 0.0)


def test_small_margin_is_ambiguous():
    label, margin = decide({"pick_and_roll": 0.75, "isolation": 0.0, "motion_offense": 0.0, "fast_break": 0.7}, 0.1)
    assert label == AMBIGUOUS and margin == pytest.approx(0.05)
    assert decide({"pick_and_roll": 0.85, "isolation": 0.0, "motion_offense": 0.0, "fast_break": 0.7}, 0.1)[0] == "pick_and_roll"


def test_no_rule_is_ambiguous_not_fast_break():
    scene = still_scene(40)
    scene[:, 10] = [10.0, 3.0]  # the ball is nowhere near a player
    weak = label_possession(scene, CONFIG)
    assert weak.label == AMBIGUOUS and weak.reasons == ["no rule fired"]
    assert set(weak.scores.values()) == {0.0}


def test_two_rules_close_give_ambiguous_end_to_end():
    """A real fast break and a real pick and roll in one possession, with equal strength."""
    scene = fast_break_scene(10, 3, n_frames=40)
    config = copy.deepcopy(CONFIG)
    config["scoring"]["min_margin"] = 1.0  # any two fired rules are closer than this
    screen = screen_scene(True, 5, n_frames=40)
    scene[22:] = screen[22:]
    scene[17:22, 1] = screen[12:17, 1]
    scene[17:22, 0] = screen[12:17, 0]
    scene[17:22, 5] = screen[12:17, 5]
    scene[17:22, 10] = screen[12:17, 10]
    weak = label_possession(scene, config)
    assert sum(value > 0 for value in weak.scores.values()) >= 2
    assert weak.label == AMBIGUOUS and "margin" in weak.reasons[-1]


def test_output_has_all_fields_and_weak_source():
    weak = label_possession(isolation_scene(40), CONFIG)
    assert weak.label_source == "weak"
    assert set(weak.scores) == set(TACTIC_CLASSES)
    assert weak.reasons and weak.reasons[0].startswith("isolation:")
    assert weak.margin == pytest.approx(sorted(weak.scores.values())[-1] - sorted(weak.scores.values())[-2])


def test_label_does_not_depend_on_player_order():
    rng = np.random.default_rng(0)
    for scene in (fast_break_scene(), screen_scene(True), isolation_scene(), motion_scene(4, 70)):
        shuffled = scene.copy()
        shuffled[:, :5] = scene[:, rng.permutation(5)]
        shuffled[:, 5:10] = scene[:, 5 + rng.permutation(5)]
        first, second = label_possession(scene, CONFIG), label_possession(shuffled, CONFIG)
        assert first.label == second.label
        assert first.scores == pytest.approx(second.scores)


def test_config_changes_rule_without_code_change():
    config = copy.deepcopy(CONFIG)
    config["fast_break"]["min_offense_ahead"] = 1
    assert fast_break_rule(fast_break_scene(10, 1), config).fired


# Reproducible table


def make_possession(pid, game, scene, label=None, source=LabelSource.unlabeled):
    return Possession(possession_id=pid, game_id=game, trajectory=scene.astype(np.float32), label=label, label_source=source)


def test_table_is_reproducible():
    possessions = [make_possession(f"g_{i}", "g", s) for i, s in enumerate((fast_break_scene(), screen_scene(True), still_scene(30)))]
    assert label_table(possessions, CONFIG).equals(label_table(possessions, CONFIG))


# Measures


def test_eta_squared_by_hand():
    # means 2 and 4, grand mean 3; between = 4 * 1 = 4; total = 1+1+1+1 ... values 1,3,3,5: 4+0+0+4 = 8
    assert eta_squared([1, 3, 3, 5], ["a", "a", "b", "b"]) == pytest.approx(0.5)
    assert eta_squared([2, 2, 2, 2], ["a", "a", "b", "b"]) == 0.0


def test_compare_weak_to_manual_by_hand():
    weak = ["pick_and_roll", "pick_and_roll", "isolation", "ambiguous"]
    manual = ["pick_and_roll", "isolation", "isolation", "fast_break"]
    result = compare_weak_to_manual(weak, manual)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["coverage"] == pytest.approx(0.75)
    assert result["accuracy_answered"] == pytest.approx(2 / 3)
    # F1: pick_and_roll 2/3, isolation 2/3, motion 0, fast_break 0
    assert result["macro_f1"] == pytest.approx((2 / 3 + 2 / 3) / 4)
    assert result["confusion_columns"][-1] == "ambiguous" and result["confusion_rows"][-1] == "other"
    assert result["confusion"][0][0] == 1 and result["confusion"][1][0] == 1
    assert result["confusion"][3][4] == 1


# Kappa, computed by hand


def test_cohen_kappa_by_hand():
    a = ["x"] * 20 + ["x"] * 5 + ["y"] * 10 + ["y"] * 15
    b = ["x"] * 20 + ["y"] * 5 + ["x"] * 10 + ["y"] * 15
    # observed 0.7; a: x .5 y .5; b: x .6 y .4; chance .5; kappa .4
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(["x", "y"], ["x", "y"]) == 1.0
    assert np.isnan(cohen_kappa(["x", "x"], ["x", "x"]))


def test_fleiss_kappa_by_hand():
    # Item agreement 1, 1/3, 1, 1/3: mean 2/3. Shares x 6/12, y 6/12: chance 1/2. kappa 1/3
    ratings = np.array([["x", "x", "x"], ["x", "x", "y"], ["y", "y", "y"], ["x", "y", "y"]])
    assert fleiss_kappa(ratings) == pytest.approx(1 / 3)
    assert fleiss_kappa(np.array([["x", "x", "x"], ["y", "y", "y"]])) == 1.0


# Annotation pack


ANNOTATION = CONFIG["annotation"]


@pytest.fixture(scope="module")
def table():
    """40 games, 40 possessions each, with labels independent of T."""
    rng = np.random.default_rng(1)
    rows = []
    names = [*TACTIC_CLASSES, AMBIGUOUS]
    for game in range(40):
        for i in range(40):
            rows.append({"possession_id": f"00215{game:05d}_{i:04d}", "game_id": f"00215{game:05d}",
                         "T": int(rng.integers(10, 151)),
                         "label": names[rng.choice(5, p=[0.3, 0.03, 0.2, 0.04, 0.43])]})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def assigned(table):
    return assign_ids_and_annotators(select_sample(table, ANNOTATION), ANNOTATION)


def test_sample_size_strata_and_seed(table, assigned):
    assert len(assigned) == ANNOTATION["n_total"] and assigned["possession_id"].is_unique
    per_game = assigned.groupby("game_id").size()
    assert per_game.index.nunique() == 40 and per_game.max() - per_game.min() <= 1
    assert assigned["T_bin"].nunique() == 4
    again = select_sample(table.sample(frac=1, random_state=3), ANNOTATION)
    assert set(again["possession_id"]) == set(assigned["possession_id"])


def test_sample_keeps_ambiguous_floor_and_label_limits(table, assigned):
    share = assigned["label"].value_counts(normalize=True)
    assert share[AMBIGUOUS] >= ANNOTATION["min_ambiguous_share"]
    assert share.max() <= ANNOTATION["max_label_share"]
    counts = assigned["label"].value_counts()
    for name in TACTIC_CLASSES:
        assert counts[name] >= ANNOTATION["min_per_class"]


def test_sample_reaches_ambiguous_floor_when_rare(table):
    rare = table.copy()
    rare.loc[rare["label"] == AMBIGUOUS, "label"] = "motion_offense"
    rare.loc[rare.index[::8], "label"] = AMBIGUOUS
    sample = select_sample(rare, ANNOTATION)
    assert (sample["label"] == AMBIGUOUS).mean() >= ANNOTATION["min_ambiguous_share"]


def test_assignment_counts(assigned):
    who = assigned["assigned_to"].value_counts()
    assert who["A,B,C"] == 50
    assert sorted((who["A"], who["B"], who["C"])) == [66, 67, 67]
    for name in "ABC":
        assert len(annotator_sheet(assigned, name)) == 50 + who[name]


def test_annotation_sheet_has_only_allowed_columns(assigned):
    sheet = annotation_sheet(assigned, ANNOTATION["annotators"])
    assert list(sheet.columns) == ["id", "label_annotator_A", "label_annotator_B", "label_annotator_C", "notes"]
    assert (sheet.drop(columns="id") == "").all().all()
    for name in "ABC":
        assert list(annotator_sheet(assigned, name).columns) == ["id", f"label_annotator_{name}", "notes"]


def test_sheets_leak_nothing(assigned):
    secrets = set(assigned["game_id"]) | set(assigned["possession_id"])
    labels = {*TACTIC_CLASSES, AMBIGUOUS}
    for sheet in [annotation_sheet(assigned, "ABC"), *[annotator_sheet(assigned, n) for n in "ABC"]]:
        text = sheet.to_csv(index=False)
        assert not any(secret in text for secret in secrets)
        assert not any(label in text for label in labels)
        for banned in ("weak", "game", "margin", "score", "possession", "assigned"):
            assert banned not in ",".join(sheet.columns)


def test_id_cannot_be_derived_from_game_or_label(assigned):
    ids = assigned["id"]
    assert ids.is_unique and ids.str.fullmatch(r"[0-9a-f]{10}").all()
    # Same draw order gives the same ids for any possessions: they depend on the seed alone
    other = assigned.copy()
    other["game_id"] = "x"
    other["possession_id"] = [f"z{i}" for i in range(len(other))]
    fresh =assign_ids_and_annotators(assigned.drop(columns=["id", "assigned_to"]), ANNOTATION)
    moved = assign_ids_and_annotators(other.drop(columns=["id", "assigned_to"]), ANNOTATION)
    assert fresh["id"].tolist() == moved["id"].tolist()
    # Sheet order follows the id, not the game
    games = assigned.sort_values("id")["game_id"].tolist()
    assert games != sorted(games)


def test_key_holds_the_link(assigned):
    key = key_table(assigned)
    assert {"id", "possession_id", "game_id", "weak_label", "assigned_to"} <= set(key.columns)
    assert set(key["id"]) == set(assigned["id"])


def test_rendered_files_exist_and_png_has_no_secret(tmp_path):
    export = load_script("export_annotation_pack")
    scene = fast_break_scene()  # the ball moves in every frame, PIL merges identical frames
    png, gif = tmp_path / "abc.png", tmp_path / "abc.gif"
    export.render_png(scene, "abc", png, FPS)
    export.render_gif(scene, gif, ANNOTATION["gif_fps"])
    assert png.stat().st_size > 1000 and gif.stat().st_size > 1000
    from PIL import Image
    with Image.open(gif) as image:
        assert image.n_frames == len(scene) and image.info["duration"] == 200
    with Image.open(png) as image:
        assert not any(k in str(image.info).lower() for k in ("game", "label", "weak"))


# Import


def write_labels(tmp_path, key, name, labels_for):
    ids = [i for i, who in zip(key["id"], key["assigned_to"]) if name in who.split(",")]
    frame = pd.DataFrame({"id": ids, f"label_annotator_{name}": [labels_for(i) for i in ids], "notes": ""})
    path = tmp_path / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def key():
    """Three shared possessions and one private for each annotator."""
    return pd.DataFrame({
        "id": ["s1", "s2", "s3", "a1", "b1", "c1"],
        "possession_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
        "game_id": ["g1"] * 6,
        "weak_label": ["isolation"] * 6,
        "assigned_to": ["A,B,C", "A,B,C", "A,B,C", "A", "B", "C"],
    })


def test_import_merges_majority_and_reports_disagreements(tmp_path, key):
    votes = {
        "A": {"s1": "isolation", "s2": "fast_break", "s3": "pick_and_roll", "a1": "other"},
        "B": {"s1": "isolation", "s2": "fast_break", "s3": "motion_offense", "b1": "fast_break"},
        "C": {"s1": "isolation", "s2": "isolation", "s3": "fast_break", "c1": "isolation"},
    }
    files = {n: write_labels(tmp_path, key, n, votes[n].get) for n in "ABC"}
    report = load_script("import_annotations").import_annotations(files, _save_key(tmp_path, key), tmp_path / "out")

    manual = pd.read_csv(tmp_path / "out" / "manual_labels.csv").set_index("possession_id")
    assert set(manual["label_source"]) == {"manual"}
    assert manual.loc["p1", "label"] == "isolation" and manual.loc["p1", "unanimous"]
    assert manual.loc["p2", "label"] == "fast_break" and not manual.loc["p2", "unanimous"]
    assert "p3" not in manual.index  # three different votes: no majority
    assert manual.loc["p4", "label"] == "other" and manual.loc["p5", "n_annotators"] == 1

    disputed = pd.read_csv(tmp_path / "out" / "disagreements.csv")
    assert set(disputed["possession_id"]) == {"p2", "p3"}
    assert report["n_shared"] == 3 and set(report["cohen"]) == {"A-B", "A-C", "B-C"}
    expected = cohen_kappa(["isolation", "fast_break", "pick_and_roll"], ["isolation", "fast_break", "motion_offense"])
    assert report["cohen"]["A-B"] == pytest.approx(expected)
    assert (tmp_path / "out" / "agreement.json").exists()


def _save_key(tmp_path, key):
    path = tmp_path / "key.csv"
    key.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("broken, message", [
    (lambda f: f.assign(label_annotator_A=f["label_annotator_A"].where(f["id"] != "s1", "zone_defense")), "invalid"),
    (lambda f: f.assign(label_annotator_A=f["label_annotator_A"].where(f["id"] != "s1", "")), "invalid"),
    (lambda f: f.assign(label_annotator_A=f["label_annotator_A"].where(f["id"] != "s1", "ambiguous")), "invalid"),
    (lambda f: f[f["id"] != "s1"], "missing ids"),
    (lambda f: pd.concat([f, f.iloc[[0]]]), "duplicate"),
    (lambda f: pd.concat([f, f.iloc[[0]].assign(id="b1")]), "not assigned"),
    (lambda f: f.rename(columns={"label_annotator_A": "label"}), "needs columns"),
])
def test_import_refuses_bad_file(tmp_path, key, broken, message):
    path = write_labels(tmp_path, key, "A", lambda i: "isolation")
    broken(pd.read_csv(path, dtype=str, keep_default_na=False)).to_csv(path, index=False)
    with pytest.raises(AnnotationError, match=message):
        read_annotator_file(path, "A", key)


def test_import_writes_nothing_when_a_file_is_bad(tmp_path, key):
    files = {n: write_labels(tmp_path, key, n, lambda i: "isolation") for n in "ABC"}
    frame = pd.read_csv(files["C"], dtype=str, keep_default_na=False)
    frame.loc[0, "label_annotator_C"] = "nope"
    frame.to_csv(files["C"], index=False)
    with pytest.raises(AnnotationError):
        load_script("import_annotations").import_annotations(files, _save_key(tmp_path, key), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_build_manual_set_keeps_all_private(key):
    labels = {n: pd.Series("isolation", index=key["id"]) for n in "ABC"}
    manual, disagreements = build_manual_set(labels, key)
    assert len(manual) == 6 and disagreements.empty


# Dataset


def labeled_possessions(n_games=20):
    """Each game has one possession per class, one ambiguous and one nobody labeled."""
    scene = still_scene(12)
    possessions = []
    for game in range(n_games):
        for name in [*TACTIC_CLASSES, AMBIGUOUS, "none"]:
            possessions.append(make_possession(f"g{game}_{name}", f"g{game}", scene))
    table = pd.DataFrame([{"possession_id": p.possession_id, "label": p.possession_id.split("_", 1)[1], "label_source": "weak"}
                          for p in possessions if not p.possession_id.endswith("none")])
    return apply_labels(possessions, table)


def test_apply_labels_keeps_sources_and_never_touches_input():
    original = [make_possession("p1", "g", still_scene(12)), make_possession("p2", "g", still_scene(12)),
                make_possession("p3", "g", still_scene(12))]
    table = pd.DataFrame({"possession_id": ["p1", "p2"], "label": ["isolation", "ambiguous"], "label_source": ["weak", "weak"]})
    out = apply_labels(original, table)
    assert (out[0].label, out[0].label_source) == ("isolation", LabelSource.weak)
    assert (out[1].label, out[1].label_source) == (None, LabelSource.weak)
    assert (out[2].label, out[2].label_source) == (None, LabelSource.unlabeled)
    assert original[0].label is None
    manual = apply_labels(original, pd.DataFrame({"possession_id": ["p1"], "label": ["other"], "label_source": ["manual"]}))
    assert (manual[0].label, manual[0].label_source) == (None, LabelSource.manual)


def test_dataset_flags_and_default_policy_keep_clear_classes():
    dataset = RealPossessionDataset(labeled_possessions(1))
    statuses = [dataset.label_status(i) for i in range(len(dataset))]
    assert statuses == [STATUS_CLEAR] * 4 + [STATUS_AMBIGUOUS, STATUS_UNLABELED]
    assert [dataset[i][1] for i in range(len(dataset))] == [0, 1, 2, 3, AMBIGUOUS_IDX, UNLABELED]
    assert CONFIG["dataset"]["train_label_policy"] == "clear_only"
    subset = dataset.training_subset(CONFIG["dataset"]["train_label_policy"])
    assert len(subset) == 4 and all(subset[i][1] >= 0 for i in range(len(subset)))
    assert len(dataset.training_subset("all")) == 6
    with pytest.raises(ValueError):
        dataset.training_subset("everything")


def test_labeled_dataset_ignores_attack_direction_in_meta():
    possessions = labeled_possessions(1)
    clean = RealPossessionDataset(possessions)[0][0].clone()
    possessions[0].meta["attack_direction"] = -1
    assert torch.equal(RealPossessionDataset(possessions)[0][0], clean)


def test_from_pickle_with_labels(tmp_path):
    import pickle
    possessions = [make_possession("p1", "g", still_scene(12))]
    path, labels = tmp_path / "p.pkl", tmp_path / "labels.csv"
    path.write_bytes(pickle.dumps(possessions))
    pd.DataFrame({"possession_id": ["p1"], "label": ["fast_break"], "label_source": ["weak"]}).to_csv(labels, index=False)
    dataset = RealPossessionDataset.from_pickle(path, labels_path=labels)
    assert dataset[0][1] == TACTIC_CLASSES.index("fast_break")


def test_split_is_by_game_with_all_classes():
    train, val, test = split_by_game(labeled_possessions(20), (0.7, 0.15, 0.15), seed=42)
    counts = check_game_split(train, val, test)
    assert set(counts) == {"train", "val", "test"}
    assert all(n > 0 for part in counts.values() for n in part.values())


def test_split_check_refuses_shared_game_and_missing_class():
    train, val, test = split_by_game(labeled_possessions(20), (0.7, 0.15, 0.15), seed=42)
    with pytest.raises(ValueError, match="both"):
        check_game_split(train, val + test[:1], test)
    with pytest.raises(ValueError, match="lacking"):
        check_game_split(train, [p for p in val if p.label != "isolation"], test)


# Game selection for the extension


def test_selection_prefers_teams_short_of_games():
    extract = load_script("extract_real_games")
    def game(away, home, day="01"):
        name = f"11.{day}.2015.{away}.at.{home}.7z"
        return {"file": name, **extract.parse_archive_name(name)}
    kept = [game("AAA", "BBB"), game("AAA", "CCC", "02"), game("BBB", "CCC", "03"), game("DDD", "AAA", "04")]
    # DDD played once, so its game comes before the games of teams that played more
    ordered = extract.select_games([game("BBB", "CCC", "20"), game("DDD", "BBB", "21")], 1, kept)
    assert ordered[0]["away"] == "DDD"
