"""
Sanity check for synthetic data: data report + logistic regression evaluated on a by-game split.
Features are computed from the trajectory only (no meta, no sequence length).
SYNTHETIC - not for reporting
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

from smartcoach.data.dataset import split_by_game
from smartcoach.schema import TACTIC_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "synthetic" / "possessions.pkl"
SPLIT_SEED = 42


def compute_features(possession) -> np.ndarray:
    """Per-possession motion features, invariant to entity order and attack direction."""
    traj = possession.trajectory  # [T, 11, 2] in feet
    ball = traj[:, 10]
    players = traj[:, :10]

    ball_step = np.linalg.norm(np.diff(ball, axis=0), axis=1)
    player_step = np.linalg.norm(np.diff(players, axis=0), axis=2)
    dist_to_ball = np.sort(np.linalg.norm(players - ball[:, None], axis=2), axis=1)

    return np.array([
        ball_step.mean(),                      # ball speed per frame
        np.percentile(ball_step, 95),          # ball speed peaks (passes)
        abs(ball[-1, 0] - ball[0, 0]),         # net ball travel along the court
        player_step.mean(),                    # overall player movement
        player_step.mean(axis=0).max(),        # busiest player
        dist_to_ball[:, 1].min(),              # closest second player (screen)
        dist_to_ball[:, 1].mean(),             # average support distance
    ], dtype=np.float64)


def to_xy(possessions):
    label_to_idx = {name: i for i, name in enumerate(TACTIC_CLASSES)}
    X = np.stack([compute_features(p) for p in possessions])
    y = np.array([label_to_idx[p.label] for p in possessions])
    return X, y


def report_data(train, val, test) -> None:
    lengths = np.array([p.trajectory.shape[0] for p in train + val + test])
    print("T (frames): min={} median={:.0f} p95={:.0f} max={}".format(
        lengths.min(), np.median(lengths), np.percentile(lengths, 95), lengths.max()))

    games = {}
    for name, split in (("train", train), ("val", val), ("test", test)):
        games[name] = {p.game_id for p in split}
        counts = {c: sum(p.label == c for p in split) for c in TACTIC_CLASSES}
        print(f"{name}: games={len(games[name])} possessions={len(split)} per_class={counts}")

    print("game overlap: train&val={} train&test={} val&test={}".format(
        len(games["train"] & games["val"]),
        len(games["train"] & games["test"]),
        len(games["val"] & games["test"])))


def main() -> None:
    print("SYNTHETIC - not for reporting")
    with open(DATA_PATH, "rb") as f:
        possessions = pickle.load(f)
    train, val, test = split_by_game(possessions, ratios=(0.7, 0.15, 0.15), seed=SPLIT_SEED)
    report_data(train, val, test)

    X_train, y_train = to_xy(train)
    X_test, y_test = to_xy(test)
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, random_state=SPLIT_SEED)
    clf.fit(scaler.transform(X_train), y_train)

    labels = list(range(len(TACTIC_CLASSES)))
    print(f"class order: {list(TACTIC_CLASSES)}")
    for name, X, y in (("TRAIN", X_train, y_train), ("TEST", X_test, y_test)):
        pred = clf.predict(scaler.transform(X))
        print(f"{name} accuracy: {accuracy_score(y, pred):.4f}")
        print(confusion_matrix(y, pred, labels=labels))


if __name__ == "__main__":
    main()
