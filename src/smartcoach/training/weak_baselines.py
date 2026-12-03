"""
Phase 3.5a: label-free baselines on the 3.4c weak labels.

WEAK-LABEL ONLY: every number here measures how well a model re-learns the 3.4c weak rules,
not how well it recognizes tactics. No hand label is read, created or imported: the only file of
the hand-labeling packs that is opened is key.csv, and only its possession_id column, to drop the
possessions sent out for labeling. Possession meta is never read; features come from the trajectory.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from smartcoach.data.dataset import collate_fn, compute_class_weights, split_by_game
from smartcoach.features.handcrafted import possession_features
from smartcoach.schema import COURT_LENGTH_FT, COURT_WIDTH_FT
from smartcoach.training.metrics import compute_metrics

WEAK_ONLY_BANNER = (
    "WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật"
)
AMBIGUOUS_LABEL = "ambiguous"
T_FEATURE = "T"
TEST_METRICS_FILE = "test_metrics.json"
SPLITS = ("train", "val", "test")
STAGE2_SUGGESTION_COLUMNS = ("suggested_tactic", "top_score", "margin", "needs_manual_review")
# Provenance written next to each run from 3.5b-prep on (read back by the manual-label evaluator)
MODEL_FILE = "model.pkl"
FIT_IDS_FILE = "fit_ids.json"        # possession ids used to fit (train) and select (val) the model
RUN_INFO_FILE = "run_info.json"
GIT_COMMIT_FILE = "git_commit.txt"
REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- provenance

def git_state(repo: Path = REPO_ROOT) -> str:
    """HEAD commit, with "-dirty" when the working tree has tracked or untracked changes; "unknown" without git."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if status else commit


def require_clean_tree(repo: Path = REPO_ROOT) -> str:
    """The commit to record; raises when the tree is dirty or git is unavailable."""
    state = git_state(repo)
    if state == "unknown" or state.endswith("-dirty"):
        raise RuntimeError(f"Working tree is not a clean commit ({state}); commit first, then rerun.")
    return state


def git_snapshot(repo: Path = REPO_ROOT) -> Dict[str, Any]:
    """{"commit", "dirty", "state"} taken now; call it BEFORE creating any output (3.5c fix of the 3.5b "-dirty")."""
    state = git_state(repo)
    if state == "unknown":
        return {"commit": None, "dirty": None, "state": state}
    return {"commit": state.removesuffix("-dirty"), "dirty": state.endswith("-dirty"), "state": state}


def is_git_ignored(path: Path, repo: Path = REPO_ROOT) -> bool:
    """True when git would ignore path (it need not exist yet)."""
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", str(Path(path).resolve())], cwd=repo,
                       capture_output=True, text=True)
    return r.returncode == 0


def prepare_output_dir(out: Path, repo: Path = REPO_ROOT, require_clean: bool = True) -> Dict[str, Any]:
    """
    Snapshot git state, then create out. Order matters: the snapshot is taken before out exists, and out
    must be gitignored so that writing into it can never make the tree dirty for a later check. Refuses an
    existing out, an out that git would track, and (require_clean) a dirty tree.
    """
    out = Path(out)
    snap = git_snapshot(repo)
    if out.exists():
        raise FileExistsError(f"{out} exists; write to a new directory")
    if not is_git_ignored(out, repo):
        raise RuntimeError(f"{out} is not gitignored; add it to .gitignore first")
    if require_clean and (snap["state"] == "unknown" or snap["dirty"]):
        raise RuntimeError(f"Working tree is not a clean commit ({snap['state']}); commit first, then rerun.")
    out.mkdir(parents=True)
    return snap


def write_provenance(run_dir: Path, fit_ids: Dict[str, Sequence[str]], info: Dict[str, Any],
                     commit: Optional[str] = None) -> None:
    """fit_ids.json (train/val possession ids), run_info.json and git_commit.txt in run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / FIT_IDS_FILE, "w", encoding="utf-8") as f:
        json.dump({k: [str(i) for i in v] for k, v in fit_ids.items()}, f)
    with open(run_dir / RUN_INFO_FILE, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    (run_dir / GIT_COMMIT_FILE).write_text((commit or git_state()) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- possessions sent out for labeling

def read_key_ids(key_csv: str | Path) -> Set[str]:
    """possession_id of the 3.4c pack. Only that column is parsed, so weak labels in key.csv are never loaded."""
    return set(pd.read_csv(key_csv, usecols=["possession_id"], dtype=str, encoding="utf-8")["possession_id"])


def _game10(values: pd.Series) -> pd.Series:
    """Stage 2 writes game_id as an integer and drops the leading zeros."""
    return values.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(10)


def match_stage2_sheet(sheet_path: str | Path, matches_path: str | Path, min_iou: float = 0.5) -> pd.DataFrame:
    """
    Map rows of the Stage 2 labeling table (Stage 1 ids) to pipeline possessions with the 3.4d matching.

    Reads only possession_id and game_id of the table (never final_label or note). A row matches
    when its Stage 1 possession has a pipeline match in the same game with IoU >= min_iou.
    """
    sheet = pd.read_csv(sheet_path, usecols=["possession_id", "game_id"], dtype=str, encoding="utf-8")
    sheet["game_id"] = _game10(sheet["game_id"])
    matches = pd.read_csv(
        matches_path, usecols=["game_id", "s1_id", "iou", "pipe_id"], dtype={"game_id": str, "s1_id": str, "pipe_id": str},
        encoding="utf-8",
    )
    merged = sheet.merge(
        matches.rename(columns={"game_id": "match_game_id"}), left_on="possession_id", right_on="s1_id", how="left"
    )
    same_game = merged["match_game_id"] == merged["game_id"]
    pipe_game = merged["pipe_id"].fillna("").str.split("_").str[0] == merged["game_id"]
    merged["matched"] = merged["iou"].fillna(0.0).ge(min_iou) & same_game & pipe_game & merged["pipe_id"].notna()
    return merged


def stage2_sheet_report(sheet_path: str | Path, matches_path: str | Path, min_iou: float = 0.5) -> Dict[str, Any]:
    """Step 0 measurement only: overlap with the pipeline and what the table shows an annotator."""
    columns = list(pd.read_csv(sheet_path, nrows=0, encoding="utf-8").columns)
    merged = match_stage2_sheet(sheet_path, matches_path, min_iou)
    matched_games = set(pd.read_csv(matches_path, usecols=["game_id"], dtype=str, encoding="utf-8")["game_id"])
    in_matched_games = merged["game_id"].isin(matched_games)
    return {
        "rows": int(len(merged)),
        "games_in_sheet": int(merged["game_id"].nunique()),
        "rows_in_games_covered_by_pipeline_match": int(in_matched_games.sum()),
        "rows_matched_iou_ge_min": int(merged["matched"].sum()),
        "distinct_pipeline_ids_matched": int(merged.loc[merged["matched"], "pipe_id"].nunique()),
        "min_iou": min_iou,
        "columns": columns,
        "suggestion_columns_visible": [c for c in STAGE2_SUGGESTION_COLUMNS if c in columns],
        "game_id_visible": "game_id" in columns,
        "possession_id_reveals_game": bool(merged["possession_id"].str.match(r"^\d{10}_").all()),
    }


# Stage 2 tables (Stage 1 ids) mapped through stage2_matches. stage2_sheet: the 300-row table the 3.4d rerun
# produced; stage2_sheet_labeled: the different 300-row table the team labeled (added in 3.5b B0).
STAGE2_SHEET_KEYS = ("stage2_sheet", "stage2_sheet_labeled")


# Id-only export of the union (v1.0.1): data/splits/excluded_ids_602.csv, written by scripts/export_excluded_ids.py.
# When configured, it replaces the raw sources, so the hand-labeled sheet need not be on disk or packaged.
EXCLUDED_IDS_KEY = "excluded_ids_file"


def file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_excluded_ids_file(path: Path, expected_sha256: Optional[str] = None) -> Set[str]:
    """Ids from the id-only file; refuses a wrong sha256, any column other than possession_id, or duplicates."""
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError(f"{path}: sha256 differs from the configured excluded_ids_sha256")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(df.columns) != ["possession_id"]:
        raise ValueError(f"{path}: expected the single column possession_id, got {list(df.columns)}")
    if df["possession_id"].duplicated().any() or (df["possession_id"] == "").any():
        raise ValueError(f"{path}: duplicate or empty ids")
    return set(df["possession_id"])


def annotated_raw_source_files(sources: Dict[str, Any]) -> List[str]:
    """The raw files the exclusion list is built from (3.4c key, Stage 2 tables, matching)."""
    keys = ["key_csv", *STAGE2_SHEET_KEYS]
    files = [sources[k] for k in keys if sources.get(k)]
    if any(sources.get(k) for k in STAGE2_SHEET_KEYS) and sources.get("stage2_matches"):
        files.append(sources["stage2_matches"])
    return files


def annotated_source_files(sources: Dict[str, Any]) -> List[str]:
    """Every file the exclusion list is read from, as configured: the id-only file if set, else the raw sources."""
    if sources.get(EXCLUDED_IDS_KEY):
        return [sources[EXCLUDED_IDS_KEY]]
    return annotated_raw_source_files(sources)


def missing_annotated_sources(sources: Dict[str, Any], root: Path) -> List[str]:
    """Configured exclusion sources that are not on disk (annotated_ids would silently skip them)."""
    return [f for f in annotated_source_files(sources) if not (root / f).exists()]


def annotated_ids(sources: Dict[str, Any], root: Path) -> Dict[str, Set[str]]:
    """
    Pipeline possession ids sent out for hand labeling. With excluded_ids_file configured: that file only
    ({excluded_ids_file: ids}, sha256 checked against excluded_ids_sha256); a missing file gives no ids (callers
    that train check missing_annotated_sources first). Otherwise per raw source (annotated_ids_from_sources).
    """
    f = sources.get(EXCLUDED_IDS_KEY)
    if f:
        path = root / f
        return {EXCLUDED_IDS_KEY: read_excluded_ids_file(path, sources.get("excluded_ids_sha256"))} \
            if path.exists() else {}
    return annotated_ids_from_sources(sources, root)


def annotated_ids_from_sources(sources: Dict[str, Any], root: Path) -> Dict[str, Set[str]]:
    """
    Pipeline possession ids sent out for hand labeling, per raw source. Missing files give no ids.
    Stage 2 tables are read through match_stage2_sheet: only possession_id and game_id, never a label.
    """
    out: Dict[str, Set[str]] = {}
    key_csv = sources.get("key_csv")
    if key_csv and (root / key_csv).exists():
        out["key_csv"] = read_key_ids(root / key_csv)
    matches = sources.get("stage2_matches")
    for key in STAGE2_SHEET_KEYS:
        sheet = sources.get(key)
        if sheet and matches and (root / sheet).exists() and (root / matches).exists():
            merged = match_stage2_sheet(root / sheet, root / matches, sources.get("min_iou", 0.5))
            out[key] = set(merged.loc[merged["matched"], "pipe_id"])
    return out


def exclusion_mask(possession_ids: Sequence[str], excluded: Dict[str, Set[str]], enabled: bool) -> np.ndarray:
    """True where the possession must be kept."""
    if not enabled:
        return np.ones(len(possession_ids), dtype=bool)
    union: Set[str] = set().union(*excluded.values()) if excluded else set()
    return np.array([pid not in union for pid in possession_ids], dtype=bool)


# ---------------------------------------------------------------- labels, split, features

def read_weak_labels(path: str | Path) -> pd.DataFrame:
    """possession_id, game_id, label of weak_labels.csv; rule inputs and scores are not read."""
    return pd.read_csv(path, usecols=["possession_id", "game_id", "label"], dtype=str, encoding="utf-8")


def encode_labels(labels: Sequence[str], class_names: Sequence[str]) -> np.ndarray:
    """Class index, or -1 when the label is not one of class_names (C4 drops ambiguous this way)."""
    index = {name: i for i, name in enumerate(class_names)}
    return np.array([index.get(label, -1) for label in labels], dtype=int)


def split_games(game_ids: Sequence[str], ratios: Sequence[float], seed: int) -> Dict[str, Set[str]]:
    """Same game split as split_by_game on the full possession list (42/9/9 games at seed 42)."""
    rows = [SimpleNamespace(game_id=g) for g in game_ids]
    parts = split_by_game(rows, ratios=tuple(ratios), seed=seed)
    return {name: {r.game_id for r in part} for name, part in zip(SPLITS, parts)}


def split_column(game_ids: Sequence[str], games: Dict[str, Set[str]]) -> np.ndarray:
    lookup = {g: name for name, gs in games.items() for g in gs}
    return np.array([lookup[g] for g in game_ids])


def t_only_matrix(lengths: Sequence[int]) -> np.ndarray:
    """The T-only feature set: exactly one column, the possession length in frames."""
    return np.asarray(lengths, dtype=np.float64).reshape(-1, 1)


def feature_sets(all_names: Sequence[str], circular: Sequence[str]) -> Dict[str, List[str]]:
    """circular14, noncircular7 (the rest of features.yaml) and all21."""
    unknown = [c for c in circular if c not in all_names]
    if unknown:
        raise ValueError(f"circular features not in features.yaml: {unknown}")
    noncircular = [n for n in all_names if n not in set(circular)]
    return {"circular14": list(circular), "noncircular7": noncircular, "all21": list(all_names)}


def compute_feature_table(trajectories: Sequence[np.ndarray], names: Sequence[str], fps: float) -> np.ndarray:
    """[N, len(names)] from trajectories only."""
    return np.stack([possession_features(t, names, fps=fps) for t in trajectories])


# ---------------------------------------------------------------- chance and metrics

def chance_macro_f1(
    y_true: np.ndarray, num_classes: int, prior: np.ndarray, n_draws: int, seed: int
) -> Dict[str, float]:
    """Expected macro-F1 of label-blind predictors: uniform random, random by train prior, majority."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    labels = list(range(num_classes))

    def score(pred: np.ndarray) -> float:
        return float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0))

    uniform = np.mean([score(rng.integers(0, num_classes, len(y_true))) for _ in range(n_draws)])
    stratified = np.mean([score(rng.choice(num_classes, len(y_true), p=prior)) for _ in range(n_draws)])
    majority = score(np.full(len(y_true), int(np.argmax(prior))))
    return {"uniform": float(uniform), "stratified": float(stratified), "majority": majority,
            "chance": float(max(uniform, stratified, majority))}


def evaluate_test_once(run_dir: Path, y_true: np.ndarray, predict: Callable[[], np.ndarray],
                       class_names: Sequence[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Score the test split exactly once per run; predict() is called only here. A second call raises."""
    path = Path(run_dir) / TEST_METRICS_FILE
    if path.exists():
        raise RuntimeError(f"Test set was already evaluated for this run: {path}")
    metrics = compute_metrics(y_true, predict(), list(class_names))
    payload = {"data_label": WEAK_ONLY_BANNER, **(extra or {}), **metrics}
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


# ---------------------------------------------------------------- tabular models

def build_tabular(name: str, num_classes: int, seed: int, model_configs: Dict[str, Dict[str, Any]]) -> Any:
    from smartcoach.models.baselines import LogRegModel, MajorityModel

    if name == "majority":
        return MajorityModel(num_classes=num_classes)
    if name == "logreg":
        c = model_configs["logreg"]
        return LogRegModel(C=c["C"], max_iter=c["max_iter"], num_classes=num_classes)
    if name == "xgboost":
        from smartcoach.models.baseline_xgb import XGBoostModel

        c = model_configs["xgboost"]
        return XGBoostModel(
            n_estimators=c["n_estimators"], early_stopping_rounds=c["early_stopping_rounds"],
            learning_rate=c["learning_rate"], max_depth=c["max_depth"], subsample=c["subsample"],
            colsample_bytree=c["colsample_bytree"], reg_lambda=c["reg_lambda"], n_jobs=c["n_jobs"],
            seed=seed, num_classes=num_classes,
        )
    raise ValueError(f"Unknown tabular model: {name}")


def run_tabular(
    name: str, X: Dict[str, np.ndarray], y: Dict[str, np.ndarray], class_names: Sequence[str], seed: int,
    model_configs: Dict[str, Dict[str, Any]], run_dir: Path, permute_train_seed: Optional[int] = None,
    save_model: bool = False,
) -> Dict[str, Any]:
    """
    Fit on train (class weights from train only), select on val, score test once.

    Tabular features are permutation invariant by construction (3.3), so val equals val after
    shuffling players and X_val is passed as the shuffled copy. permute_train_seed shuffles the train
    labels for the label-shuffle control. save_model pickles the fitted model to run_dir/model.pkl
    before the test split is scored.
    """
    k = len(class_names)
    y_train = y["train"]
    if permute_train_seed is not None:
        y_train = np.random.default_rng(permute_train_seed).permutation(y_train)
    np.random.seed(seed)
    started = time.perf_counter()
    model = build_tabular(name, k, seed, model_configs)
    weights = compute_class_weights(y_train.tolist(), k).numpy()[y_train]
    model.fit(X["train"], y_train, weights, X_val=X["val"], y_val=y["val"], X_val_shuffled=X["val"])
    seconds = time.perf_counter() - started
    val = compute_metrics(y["val"], model.predict(X["val"]), list(class_names))
    if save_model:
        if (Path(run_dir) / TEST_METRICS_FILE).exists():
            raise RuntimeError(f"Test set was already evaluated for this run: {run_dir}")
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(run_dir) / MODEL_FILE, "wb") as f:
            pickle.dump(model, f)
    test = evaluate_test_once(run_dir, y["test"], lambda: model.predict(X["test"]), class_names,
                              {"seed": seed, "best_epoch": model.best_epoch})
    n_params = model.num_parameters()
    return {"val": val, "test": test, "seconds": seconds, "n_params": n_params, "best_epoch": model.best_epoch}


# ---------------------------------------------------------------- sequence models

def resample_trajectory(trajectory: np.ndarray, steps: int) -> np.ndarray:
    """Linear interpolation of [T, 11, 2] to [steps, 11, 2] on a uniform grid; each entity on its own."""
    t = trajectory.shape[0]
    if t == 1:
        return np.repeat(trajectory, steps, axis=0)
    src = np.linspace(0.0, t - 1, steps)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, t - 1)
    w = (src - i0)[:, None, None]
    return trajectory[i0] * (1.0 - w) + trajectory[i1] * w


def normalize_feet(trajectory: np.ndarray) -> np.ndarray:
    """Same normalization as RealPossessionDataset ("-1_1"), clipped."""
    out = trajectory.astype(np.float32).copy()
    out[:, :, 0] = out[:, :, 0] / COURT_LENGTH_FT * 2 - 1
    out[:, :, 1] = out[:, :, 1] / COURT_WIDTH_FT * 2 - 1
    return np.clip(out, -1.0, 1.0)


class WeakSequenceDataset(Dataset):
    """Trajectories with integer weak labels; never reads meta. resample_steps fixes the length."""

    def __init__(self, trajectories: Sequence[np.ndarray], labels: Sequence[int], resample_steps: Optional[int] = None):
        if resample_steps is not None:
            trajectories = [resample_trajectory(t, resample_steps) for t in trajectories]
        self.x = [torch.from_numpy(normalize_feet(t)) for t in trajectories]
        self.y = [int(v) for v in labels]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        x = self.x[idx]
        return x, self.y[idx], x.shape[0], torch.ones(x.shape[0], dtype=torch.bool), torch.full((3,), float("nan"))


def build_sequence_model(name: str, model_config: Dict[str, Any], features_config: Dict[str, Any], num_classes: int):
    from smartcoach.models.cnn_lstm import CNNLSTMClassifier
    from smartcoach.models.lstm import LSTMClassifier

    c = model_config
    if name == "lstm":
        return LSTMClassifier(features_config, "-1_1", hidden_size=c["hidden_size"], num_layers=c["num_layers"],
                              dropout=c["dropout"], bidirectional=c["bidirectional"], num_classes=num_classes)
    if name == "cnnlstm":
        return CNNLSTMClassifier(features_config, "-1_1", conv_channels=c["conv_channels"], kernel_size=c["kernel_size"],
                                 hidden_size=c["hidden_size"], num_layers=c["num_layers"], dropout=c["dropout"],
                                 num_classes=num_classes)
    raise ValueError(f"Unknown sequence model: {name}")


def make_loaders(datasets: Dict[str, Dataset], batch_size: int, seed: int) -> Dict[str, Optional[DataLoader]]:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: None if ds is None else DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"),
                                                 generator=generator if name == "train" else None,
                                                 collate_fn=collate_fn)
        for name, ds in datasets.items()
    }


def build_trainer(name: str, model_config: Dict[str, Any], features_config: Dict[str, Any],
                  train_config: Dict[str, Any], class_names: Sequence[str], datasets: Dict[str, Dataset],
                  seed: int, epochs: int, patience: int, batch_size: int, run_dir: Path):
    from smartcoach.training.trainer import Trainer, set_seed

    set_seed(seed)
    model = build_sequence_model(name, model_config, features_config, len(class_names))
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["lr"], weight_decay=train_config["weight_decay"])
    config = {
        **train_config, "seed": seed, "epochs": epochs, "patience": patience, "batch_size": batch_size,
        "class_names": list(class_names), "data_label": WEAK_ONLY_BANNER, "model_name": name,
        "model": {**model_config, "augmentation": {"permute_players": False, "flip_court_prob": 0.0}},
        "data": {"normalize_mode": "-1_1"},
    }
    loaders = make_loaders(datasets, batch_size, seed)
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return Trainer(model, optimizer, loaders["train"], loaders["val"], loaders.get("test"),
                   torch.device("cpu"), config, run_dir)
