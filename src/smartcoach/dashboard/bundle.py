"""Bundle dashboard Giai đoạn 4B (outputs/dashboard_bundle/, gitignore vì chứa nhãn người): dựng và nạp.

Chỉ đọc artifact đã đóng băng; không gọi model, không tính SHAP mới (CLAUDE.md, Giai đoạn 4).
- Xác suất M4 B0 trên tập a (test weak) = softmax(expected_value + tổng SHAP) theo từng seed, rồi trung bình 3 seed;
  số dự đoán theo lớp của từng seed phải khớp outputs/shap/run2/info.json, lệch thì dừng.
- Tập b (E-main): xác suất khóa của outputs/3.5b/preds/M4_xgboost_all21_s*.parquet (sha256 theo preds_manifest),
  trung bình 3 seed; xác suất suy từ SHAP phải khớp (≤ 1e-4).
- Gói mù 60: chỉ đọc cột possession_id (id Stage 1) của blind_key_v1.csv, ánh xạ sang pipe_id qua file dự đoán đã
  khóa; mọi pipe_id đó bị loại khỏi MỌI file của bundle; manifest chỉ ghi sha256 của từng id.
- Nhãn người: chỉ E-main trừ gói mù (160 pha).
- Tất định: không dấu thời gian trong file dữ liệu, sắp xếp cố định, parquet không nén.

Bundle gồm: possessions.parquet, shap_detail.parquet (mọi pha có SHAP), demo_detail.parquet (40), traj/<id>.npy (40),
context.parquet (8 phép), numbers.json, manifest.json.
"""

from __future__ import annotations

import hashlib
import io
import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from smartcoach import numbers as nb
from smartcoach.dashboard import context as ctx
from smartcoach.dashboard.data import CLASSES5, P4_COLS, P5_COLS, TACTICS4, sha256_of
from smartcoach.labeling.weak import holder_track

ROOT = Path(__file__).resolve().parents[3]
BUNDLE_DIR = ROOT / "outputs" / "dashboard_bundle"
SEEDS = (42, 43, 44)
DEMO_SALT = "stage4-demo-v1"
PRED_SOURCE_B0 = "M4 B0"
PRED_SOURCE_OOF = "OOF"
DASH_DOC = "configs/dashboard_numbers.yaml"
INDEX_COLUMNS = ["possession_id", "game_id", "quarter", "game_clock_start", "T", "interp_ratio", "offense_team"]
OUTPUT_FILES = ["possessions.parquet", "shap_detail.parquet", "demo_detail.parquet", "context.parquet", "numbers.json"]
DEMO_PLAN = {"D1": 10, "D2": 16, "D3": 14}
FIGURE_RE = re.compile(r"^\d{2}_(\d{10}_\d{4})\.png$")
# Tracked artifacts read directly by the "Mô hình" page; their sha256 goes into the manifest and the page checks it.
MODEL_PAGE_ARTIFACTS = [
    "reports/3.5b/metrics/summary.csv",
    "reports/3.5c/run1/1c_points.csv",
    "reports/3.5c/run1/info.json",
    "reports/shap/3b_per_class.csv",
    "reports/3d2/summary.json",
    "paper/figures/confusion_best.png",
    "paper/figures/shap_importance_global.png",
    "paper/figures/shap_beeswarm_global.png",
    "docs/limitations.md",
]


class BundleError(RuntimeError):
    """Input or check failure: the bundle is not written."""


@dataclass
class BundlePaths:
    root: Path = ROOT
    pkl: str = "data/real/possessions_unlabeled.pkl"
    index: str = "data/real/possessions_index.csv"
    weak_labels: str = "data/real/weak_labels.csv"
    oof: str = "outputs/3d/tactic_oof.parquet"
    oof_sha: str = "reports/3d1/output_sha256.txt"
    preds_dir: str = "outputs/3.5b/preds"
    joined: str = "outputs/3.5b/private/joined_predictions_labels.parquet"
    blind_key: str = "data/annotations/blind_key/blind_key_v1.csv"
    excluded_ids: str = "data/splits/excluded_ids_602.csv"
    shap_dir: str = "outputs/shap/run2"
    figures_dir: str = "outputs/3.5b/figures"
    comparisons: str = "reports/3d2/comparisons.csv"
    usage: str = "reports/3d2/usage_by_dimension.csv"
    prereg_3d2: str = "configs/3d2_prereg.yaml"
    shap_plan: str = "configs/shap_plan.yaml"
    labeling_cfg: str = "configs/labeling.yaml"
    dash_numbers: str = DASH_DOC
    registry: str = "reports/numbers_registry.csv"
    feature_dict: str = "configs/feature_dictionary_vi.yaml"

    def p(self, rel: str) -> Path:
        return self.root / rel


def _hash_id(pid: str, salt: str) -> str:
    return hashlib.sha256((pid + salt).encode("utf-8")).hexdigest()


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df.reset_index(drop=True).to_parquet(path, index=False, compression=None)


def _write_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- inputs
def blind_stage1_ids(paths: BundlePaths) -> set:
    """Stage 1 ids of the 60 blind-pack possessions. Reads ONLY the possession_id column of the key."""
    return set(pd.read_csv(paths.p(paths.blind_key), usecols=["possession_id"], dtype=str)["possession_id"])


def blind_pipe_ids(paths: BundlePaths) -> List[str]:
    """pipe_ids of the 60 blind-pack possessions (Stage 1 id -> pipe_id through the locked prediction file)."""
    stage1 = blind_stage1_ids(paths)
    m = pd.read_parquet(paths.p(paths.preds_dir) / "M4_xgboost_all21_s42.parquet", columns=["pipe_id", "stage1_id"])
    ids = sorted(m.loc[m["stage1_id"].isin(stage1), "pipe_id"].unique())
    if len(ids) != len(stage1):
        raise BundleError(f"blind pack: {len(stage1)} ids, {len(ids)} mapped to pipe_id")
    return ids


def check_preds_manifest(paths: BundlePaths) -> Dict[str, str]:
    man = json.loads((paths.p(paths.preds_dir) / "preds_manifest.json").read_text(encoding="utf-8"))
    out = {}
    for seed in SEEDS:
        f = paths.p(paths.preds_dir) / f"M4_xgboost_all21_s{seed}.parquet"
        got = sha256_of(f)
        if got != man["files"][f.name]["sha256"]:
            raise BundleError(f"{f.name}: sha256 differs from preds_manifest.json")
        out[f.name] = got
    return out


def check_shap_info(paths: BundlePaths) -> dict:
    info = json.loads((paths.p(paths.shap_dir) / "info.json").read_text(encoding="utf-8"))
    if not info.get("checks_pass"):
        raise BundleError("SHAP run: checks_pass is not true")
    for name, want in info["files"].items():
        if name.startswith("shap_pathdep"):
            continue
        if sha256_of(paths.p(paths.shap_dir) / name) != want:
            raise BundleError(f"SHAP {name}: sha256 differs from info.json")
    return info


def check_oof_sha(paths: BundlePaths) -> str:
    want = None
    for line in paths.p(paths.oof_sha).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == "tactic_oof.parquet":
            want = parts[0].lower()
    got = sha256_of(paths.p(paths.oof))
    if got != want:
        raise BundleError("tactic_oof.parquet: sha256 differs from reports/3d1/output_sha256.txt")
    return got


def load_shap(paths: BundlePaths, set_key: str, classes: List[str], features: List[str]):
    """Mean over seeds of SHAP [n, 21, 5] and expected_value [5]; per-seed probabilities."""
    sv_seeds, ev_seeds, ids = [], [], None
    for seed in SEEDS:
        df = pd.read_parquet(paths.p(paths.shap_dir) / f"shap_{set_key}_s{seed}.parquet")
        per_class = []
        ev = []
        for c in classes:
            d = df[df["class"] == c].sort_values("pipe_id")
            if ids is None:
                ids = d["pipe_id"].to_numpy()
            elif not np.array_equal(ids, d["pipe_id"].to_numpy()):
                raise BundleError(f"SHAP {set_key} s{seed} {c}: possession order differs")
            per_class.append(d[features].to_numpy())
            evs = d["expected_value"].unique()
            if len(evs) != 1:
                raise BundleError("expected_value not constant")
            ev.append(float(evs[0]))
        sv_seeds.append(np.stack(per_class, axis=-1))  # [n, 21, 5]
        ev_seeds.append(np.array(ev))
    probs = [softmax(ev[None, :] + sv.sum(axis=1)) for sv, ev in zip(sv_seeds, ev_seeds)]
    return ids, np.mean(sv_seeds, axis=0), np.mean(ev_seeds, axis=0), probs


# ---------------------------------------------------------------- demo selection
LEVEL_RULE = ("tam phân vị (numpy.quantile, nội suy tuyến tính, q = 1/3 và 2/3) của từng đặc trưng trên tập a "
              "(test weak, features_a.parquet, mọi pha); giá trị ≤ ngưỡng 1/3: thấp; > ngưỡng 2/3: cao; còn lại: "
              "trung bình. So giá trị chưa làm tròn.")


def feature_level_thresholds(feat_a: pd.DataFrame, features: List[str]) -> Dict[str, List[float]]:
    """[q1/3, q2/3] of every feature over set a (test weak). Computed once, in the bundle manifest."""
    return {f: [float(x) for x in np.quantile(feat_a[f].to_numpy(dtype=np.float64), [1 / 3, 2 / 3])]
            for f in features}


def pick(pool: pd.DataFrame, k: int, salt: str = DEMO_SALT) -> List[str]:
    """First k possession ids of the pool by sha256(id + salt), ascending."""
    ids = sorted(pool["possession_id"], key=lambda x: _hash_id(x, salt))
    return ids[:k]


def select_demo(poss: pd.DataFrame, d1_ids: List[str]) -> (pd.DataFrame, Dict[str, Any]):
    """D1 (figures), D2 (E-main minus blind minus D1, human label x M4 B0 right/wrong, 2 each), D3 (test weak: 2 per
    M4 B0 class + 4 rule-empty with a non-ambiguous prediction). Missing picks are recorded, never refilled."""
    chosen: Dict[str, str] = {}
    report: Dict[str, Any] = {"cells": {}, "shortfall": {}}
    for pid in d1_ids:
        chosen[pid] = "D1"
    report["cells"]["D1"] = len(d1_ids)
    emain = poss[poss["human_label"].notna() & ~poss["possession_id"].isin(chosen)]
    for lab in TACTICS4:
        for ok in (True, False):
            cell = emain[(emain["human_label"] == lab) & ((emain["m4b0_pred5"] == lab) == ok)]
            got = pick(cell, 2)
            name = f"D2|{lab}|{'dung' if ok else 'sai'}"
            report["cells"][name] = len(got)
            if len(got) < 2:
                report["shortfall"][name] = 2 - len(got)
            for pid in got:
                chosen[pid] = "D2"
    seta = poss[(poss["shap_set"] == "a") & ~poss["possession_id"].isin(chosen)]
    for c in CLASSES5:
        got = pick(seta[seta["m4b0_pred5"] == c], 2)
        name = f"D3|pred={c}"
        report["cells"][name] = len(got)
        if len(got) < 2:
            report["shortfall"][name] = 2 - len(got)
        for pid in got:
            chosen[pid] = "D3"
    rest = seta[~seta["possession_id"].isin(chosen) & seta["weak_rule_empty"] & (seta["m4b0_pred5"] != "ambiguous")]
    got = pick(rest, 4)
    report["cells"]["D3|rule_empty_model_decides"] = len(got)
    if len(got) < 4:
        report["shortfall"]["D3|rule_empty_model_decides"] = 4 - len(got)
    for pid in got:
        chosen[pid] = "D3"
    report["total"] = len(chosen)
    return pd.DataFrame({"possession_id": list(chosen), "demo_group": list(chosen.values())}), report


# ---------------------------------------------------------------- numbers
def build_numbers(paths: BundlePaths) -> Dict[str, Any]:
    entries = yaml.safe_load(paths.p(paths.dash_numbers).read_text(encoding="utf-8"))["numbers"]
    reg = {r["id"]: r for r in nb.read_registry(paths.p(paths.registry))}
    out = {}
    for key, e in entries.items():
        row = reg.get(e["registry_id"])
        if row is None or row["doc"] != DASH_DOC or row["printed"] != e["printed"]:
            raise BundleError(f"numbers: {key} has no matching registry row")
        why = nb.check_row(paths.root, row)
        if why:
            raise BundleError(f"numbers: {key} ({row['id']}): {why}")
        out[key] = {"printed": row["printed"], "value": float(row["value"]), "decimals": int(row["decimals"]),
                    "registry_id": row["id"], "source_file": row["source_file"], "locator": row["locator"],
                    "label": e["label"]}
    return out


# ---------------------------------------------------------------- build
@dataclass
class BuildResult:
    out: Path
    manifest: Dict[str, Any] = field(default_factory=dict)


def build_bundle(out: Path, snap: Dict[str, Any], paths: Optional[BundlePaths] = None) -> BuildResult:
    """Write the bundle into the (existing, empty) directory out. snap = git state taken BEFORE out was created."""
    paths = paths or BundlePaths()
    out = Path(out)
    if snap.get("dirty") is not False:
        raise BundleError(f"source tree must be a clean commit (dirty=false), got {snap}")
    if any(out.iterdir()):
        raise BundleError(f"{out} is not empty")

    plan = yaml.safe_load(paths.p(paths.shap_plan).read_text(encoding="utf-8"))
    classes = plan["model"]["classes"]
    if classes != CLASSES5:
        raise BundleError(f"class order {classes} != {CLASSES5}")
    fdict = yaml.safe_load(paths.p(paths.feature_dict).read_text(encoding="utf-8"))["features"]
    features = list(fdict)
    inputs: Dict[str, str] = {}

    # --- integrity of locked inputs
    inputs.update({f"{paths.preds_dir}/{k}": v for k, v in check_preds_manifest(paths).items()})
    shap_info = check_shap_info(paths)
    inputs[paths.oof] = check_oof_sha(paths)
    prereg_cells = ctx.parse_prereg_cells(yaml.safe_load(paths.p(paths.prereg_3d2).read_text(encoding="utf-8")))
    if prereg_cells != ctx.COMPARISON_CELLS:
        raise BundleError(f"comparison cells differ from the 3d-2 prereg: {prereg_cells}")

    blind = blind_pipe_ids(paths)
    blind_set = set(blind)

    # --- OOF (12089) + index metadata (whitelist) + weak labels + exclusion flags
    oof = pd.read_parquet(paths.p(paths.oof))
    idx = pd.read_csv(paths.p(paths.index), dtype={"possession_id": str, "game_id": str},
                      usecols=INDEX_COLUMNS + ["drop_reason"])
    idx = idx[idx["drop_reason"].isna()].drop(columns="drop_reason")
    weak = pd.read_csv(paths.p(paths.weak_labels), dtype={"possession_id": str}, usecols=["possession_id", "label"])
    excl = set(pd.read_csv(paths.p(paths.excluded_ids), dtype=str).iloc[:, 0])
    poss = oof[["possession_id", "game_id", "fold", "excluded_from_fit", "weak_label", "tactic", "confidence",
                *P5_COLS, *P4_COLS]].merge(idx.drop(columns="game_id"), on="possession_id", how="left",
                                           validate="1:1")
    if poss["T"].isna().any():
        raise BundleError("OOF possession missing from the index")
    w = weak.set_index("possession_id")["label"]
    if not (poss["weak_label"].to_numpy() == w.loc[poss["possession_id"]].to_numpy()).all():
        raise BundleError("weak_label of tactic_oof differs from data/real/weak_labels.csv")
    if not (poss["excluded_from_fit"].to_numpy() == poss["possession_id"].isin(excl).to_numpy()).all():
        raise BundleError("excluded_from_fit differs from data/splits/excluded_ids_602.csv")
    poss = poss.rename(columns={"tactic": "oof_pred4", "confidence": "oof_confidence",
                                **{c: f"oof_{c}" for c in P5_COLS + P4_COLS}})
    poss["oof_pred5"] = np.array(CLASSES5)[poss[[f"oof_{c}" for c in P5_COLS]].to_numpy().argmax(1)]
    poss["weak_rule_empty"] = poss["weak_label"] == "ambiguous"

    # --- M4 B0 probabilities: set a from SHAP, set b from locked predictions
    ids_a, sv_a, ev_a, probs_a = load_shap(paths, "a", classes, features)
    for seed, pr in zip(SEEDS, probs_a):
        counts = np.bincount(pr.argmax(1), minlength=len(classes)).tolist()
        want = shap_info["seeds"][str(seed)]["checks"]["a"]["pred_counts"]
        if counts != want:
            raise BundleError(f"set a seed {seed}: predicted counts {counts} != info.json {want}")
    ids_b, sv_b, ev_b, probs_b_shap = load_shap(paths, "b", classes, features)
    locked = []
    for seed in SEEDS:
        lp = pd.read_parquet(paths.p(paths.preds_dir) / f"M4_xgboost_all21_s{seed}.parquet").set_index("pipe_id")
        locked.append(lp.loc[ids_b, [f"prob_{c}" for c in classes]].to_numpy())
    max_diff = float(max(np.abs(a - b).max() for a, b in zip(probs_b_shap, locked)))
    if max_diff > 1e-4:
        raise BundleError(f"set b: SHAP-derived probabilities differ from locked ones by {max_diff}")
    m4 = pd.DataFrame({"possession_id": np.concatenate([ids_a, ids_b]),
                       "shap_set": ["a"] * len(ids_a) + ["b"] * len(ids_b)})
    pm = np.vstack([np.mean(probs_a, axis=0), np.mean(locked, axis=0)])
    for k, c in enumerate(classes):
        m4[f"m4b0_p5_{c}"] = pm[:, k]
    m4["m4b0_pred5"] = np.array(classes)[pm.argmax(1)]
    m4["m4b0_pred4"] = np.array(classes[:4])[pm[:, :4].argmax(1)]
    if m4["possession_id"].duplicated().any():
        raise BundleError("a possession is in both SHAP sets")
    poss = poss.merge(m4, on="possession_id", how="left", validate="1:1")
    poss["has_shap"] = poss["shap_set"].notna()
    poss["pred_source"] = np.where(poss["has_shap"], PRED_SOURCE_B0, PRED_SOURCE_OOF)

    # --- human labels: E-main minus blind only
    j = pd.read_parquet(paths.p(paths.joined), columns=["pipe_id", "final_label", "in_E-main"])
    allowed = j[j["in_E-main"] & ~j["pipe_id"].isin(blind_set)]
    if len(allowed) != 160:
        raise BundleError(f"E-main minus blind pack has {len(allowed)} possessions, expected 160")
    bad = sorted(set(allowed["final_label"]) - set(TACTICS4))
    if bad:
        raise BundleError(f"unexpected human labels in E-main: {bad}")
    poss = poss.merge(allowed[["pipe_id", "final_label"]].rename(
        columns={"pipe_id": "possession_id", "final_label": "human_label"}), on="possession_id", how="left",
        validate="1:1")

    # --- drop the blind pack from everything
    n_before = len(poss)
    poss = poss[~poss["possession_id"].isin(blind_set)].copy()
    n_blind_dropped = n_before - len(poss)
    n_collide = int(poss["possession_id"].isin(blind_stage1_ids(paths)).sum())

    # --- demo set
    d1 = []
    for f in sorted(paths.p(paths.figures_dir).glob("*.png")):
        m = FIGURE_RE.match(f.name)
        if m:
            d1.append(m.group(1))
    if len(d1) != DEMO_PLAN["D1"] or set(d1) & blind_set or not set(d1) <= set(allowed["pipe_id"]):
        raise BundleError("D1: figures are not 10 E-main possessions outside the blind pack")
    demo, demo_report = select_demo(poss, d1)
    poss = poss.merge(demo, on="possession_id", how="left", validate="1:1")
    poss["in_demo"] = poss["demo_group"].notna()

    poss = poss.sort_values("possession_id").reset_index(drop=True)
    col_order = (["possession_id", "game_id", "quarter", "game_clock_start", "T", "interp_ratio", "offense_team",
                  "fold", "excluded_from_fit", "weak_label", "weak_rule_empty",
                  "pred_source", "has_shap", "shap_set", "in_demo", "demo_group", "human_label",
                  "oof_pred5", "oof_pred4", "oof_confidence"] + [f"oof_{c}" for c in P5_COLS + P4_COLS]
                 + ["m4b0_pred5", "m4b0_pred4"] + [f"m4b0_p5_{c}" for c in classes])
    poss = poss[col_order]

    # --- SHAP detail (predicted class of M4 B0), every possession with SHAP outside the blind pack
    feat_a = pd.read_parquet(paths.p(paths.shap_dir) / "features_a.parquet")
    levels = feature_level_thresholds(feat_a, features)
    feat = pd.concat([feat_a, pd.read_parquet(paths.p(paths.shap_dir) / "features_b.parquet")])
    feat = feat.set_index("pipe_id")
    sv_all = np.concatenate([sv_a, sv_b])
    ev_all = np.vstack([np.tile(ev_a, (len(ids_a), 1)), np.tile(ev_b, (len(ids_b), 1))])
    pred_k = pm.argmax(1)
    rows = np.arange(len(m4))
    sd = pd.DataFrame({"possession_id": m4["possession_id"], "shap_class": np.array(classes)[pred_k],
                       "expected_value": ev_all[rows, pred_k]})
    for i, f in enumerate(features):
        sd[f"shap_{f}"] = sv_all[rows, i, pred_k]
    for f in features:
        sd[f"feat_{f}"] = feat.loc[sd["possession_id"], f].to_numpy()
    sd = sd[~sd["possession_id"].isin(blind_set)].sort_values("possession_id").reset_index(drop=True)

    # --- demo detail + trajectories
    with open(paths.p(paths.pkl), "rb") as fh:
        possessions = pickle.load(fh)
    by_id = {p.possession_id: p for p in possessions}
    lab_cfg = yaml.safe_load(paths.p(paths.labeling_cfg).read_text(encoding="utf-8"))
    demo_rows = poss[poss["in_demo"]].merge(sd, on="possession_id", how="left", validate="1:1")
    if demo_rows["shap_class"].isna().any():
        raise BundleError("a demo possession has no SHAP")
    traj_dir = out / "traj"
    traj_dir.mkdir()
    holders, traj_sha = [], {}
    for pid in demo_rows["possession_id"]:
        t = np.asarray(by_id[pid].trajectory, dtype=np.float32)
        holders.append(holder_track(t.astype(np.float64), lab_cfg).astype(np.int64).tolist())
        buf = io.BytesIO()
        np.save(buf, t, allow_pickle=False)
        (traj_dir / f"{pid}.npy").write_bytes(buf.getvalue())
    demo_rows["holder_track"] = holders
    direction = check_direction(possessions, paths)

    # --- context (8 registered comparisons, no absolute shares)
    comp = pd.read_csv(paths.p(paths.comparisons))
    context_df = ctx.build_context_table(comp)
    usage_cells = set(map(tuple, pd.read_csv(paths.p(paths.usage))[["dimension", "cell"]].drop_duplicates().to_numpy()))
    for dim, cells in ctx.DIMENSIONS.items():
        missing = [c for c in cells if (dim, c) not in usage_cells]
        if missing:
            raise BundleError(f"3d-2 usage has no cell {dim} {missing}")

    numbers = build_numbers(paths)

    # --- write
    _write_parquet(poss, out / "possessions.parquet")
    _write_parquet(sd, out / "shap_detail.parquet")
    _write_parquet(demo_rows.sort_values("possession_id"), out / "demo_detail.parquet")
    _write_parquet(context_df, out / "context.parquet")
    _write_json(numbers, out / "numbers.json")

    for rel in (paths.pkl, paths.index, paths.weak_labels, paths.joined, paths.blind_key, paths.excluded_ids,
                f"{paths.preds_dir}/preds_manifest.json", paths.comparisons, paths.usage, paths.prereg_3d2,
                paths.shap_plan, paths.labeling_cfg, paths.dash_numbers, paths.registry, paths.feature_dict,
                f"{paths.shap_dir}/info.json"):
        inputs[rel] = sha256_of(paths.p(rel))
    for s in ("a", "b"):
        inputs[f"{paths.shap_dir}/features_{s}.parquet"] = sha256_of(paths.p(paths.shap_dir) / f"features_{s}.parquet")
        for seed in SEEDS:
            rel = f"{paths.shap_dir}/shap_{s}_s{seed}.parquet"
            inputs[rel] = sha256_of(paths.p(rel))
    for f in sorted(paths.p(paths.figures_dir).glob("*.png")):
        inputs[f"{paths.figures_dir}/{f.name}"] = sha256_of(f)
    model_page = {rel: sha256_of(paths.p(rel)) for rel in MODEL_PAGE_ARTIFACTS}

    outputs = {name: sha256_of(out / name) for name in OUTPUT_FILES}
    outputs.update({f"traj/{f.name}": sha256_of(f) for f in sorted(traj_dir.glob("*.npy"))})
    manifest = {
        "banner": "KHÁM PHÁ. Bundle dashboard Giai đoạn 4B: chỉ đọc artifact đã đóng băng; chứa nhãn người "
                  "(E-main trừ gói mù), KHÔNG công khai.",
        "git": {"commit": snap.get("commit"), "dirty": snap.get("dirty"), "state": snap.get("state")},
        "inputs_sha256": dict(sorted(inputs.items())),
        "outputs_sha256": dict(sorted(outputs.items())),
        "model_page_artifacts_sha256": model_page,
        "counts": {
            "oof_rows": int(n_before), "blind_dropped": int(n_blind_dropped), "possessions": int(len(poss)),
            "has_shap": int(poss["has_shap"].sum()), "shap_set_a": int((poss["shap_set"] == "a").sum()),
            "shap_set_b": int((poss["shap_set"] == "b").sum()), "human_labels": int(poss["human_label"].notna().sum()),
            "demo": int(poss["in_demo"].sum()), "interp_ratio_gt0": int((poss["interp_ratio"] > 0).sum()),
        },
        "m4b0_checks": {
            "set_a_pred_counts_equal_shap_info": True,
            "set_b_max_abs_diff_shap_vs_locked": max_diff,
            "set_a_pred5_counts_mean3": {c: int((m4.loc[m4["shap_set"] == "a", "m4b0_pred5"] == c).sum())
                                         for c in classes},
        },
        "blind_pack_excluded_sha256": sorted(hashlib.sha256(x.encode("utf-8")).hexdigest() for x in blind),
        "blind_stage1_string_collisions": {
            "n": int(n_collide),
            "note": "Stage 1 ids of the blind key share the format game_nnnn with pipeline ids but are numbered "
                    "differently; these many Stage 1 strings equal the pipe_id of a DIFFERENT pipeline possession "
                    "(not in the blind pack). Kept, as decided by the reviewer (06/12/2026): the blind pack is "
                    "excluded by its pipe_id.",
        },
        "demo": {**demo_report, "rule": f"sha256(possession_id + '{DEMO_SALT}') ascending, first k per cell",
                 "plan": DEMO_PLAN},
        "attack_direction": direction,
        "feature_levels": {"rule": LEVEL_RULE, "set": "a", "n": int(len(feat_a)),
                           "thresholds": dict(sorted(levels.items()))},
        "pred_sources": {PRED_SOURCE_B0: "M4 xgboost all21, checkpoint B0, mean of seeds 42/43/44 (set a: "
                                         "softmax(expected_value + sum SHAP); set b: locked 3.5b predictions)",
                         PRED_SOURCE_OOF: "outputs/3d/tactic_oof.parquet (3d-1 cross-fitting, mean of 3 seeds)"},
    }
    _write_json(manifest, out / "manifest.json")
    return BuildResult(out=out, manifest=manifest)


def check_direction(possessions, paths: BundlePaths) -> Dict[str, Any]:
    """
    Is the pkl normalized to one attack direction? Evidence from the index: at the shot frame, the pkl ball x must
    match the raw release x mirrored by attack_direction_source (x' = 94 - x when -1). Reported per direction; the
    page may write "Hướng tấn công đã chuẩn hóa" only when normalized is true.
    """
    idx = pd.read_csv(paths.p(paths.index), dtype={"possession_id": str},
                      usecols=["possession_id", "attack_direction_source", "shot_release_x",
                               "shot_seconds_after_start", "drop_reason"])
    idx = idx[idx["drop_reason"].isna()].set_index("possession_id")
    res: Dict[str, Any] = {}
    for d in (-1, 1):
        err_f, err_n, right = [], [], []
        for p in possessions:
            r = idx.loc[p.possession_id]
            if r["attack_direction_source"] != d:
                continue
            right.append(float((p.trajectory[:, 10, 0] > 47).mean()))
            if pd.isna(r["shot_release_x"]) or pd.isna(r["shot_seconds_after_start"]):
                continue
            f = int(round(r["shot_seconds_after_start"] * 5))
            if f >= p.trajectory.shape[0]:
                continue
            x = float(p.trajectory[f, 10, 0])
            err_f.append(abs(x - (r["shot_release_x"] if d == 1 else 94 - r["shot_release_x"])))
            err_n.append(abs(x - r["shot_release_x"]))
        res[str(d)] = {"n": len(right), "n_shots": len(err_f),
                       "median_err_ft_if_normalized": round(float(np.median(err_f)), 2),
                       "median_err_ft_if_raw": round(float(np.median(err_n)), 2),
                       "mean_share_frames_ball_right_half": round(float(np.mean(right)), 3)}
    m1 = res["-1"]
    normalized = (m1["median_err_ft_if_normalized"] < 10 and m1["median_err_ft_if_raw"] > 30
                  and res["1"]["median_err_ft_if_normalized"] < 10)
    return {"normalized": bool(normalized), "attacks_towards": "+x (phải)" if normalized else None,
            "evidence": res,
            "method": "shot frame of the index (shot_release_x raw, attack_direction_source): pkl ball x vs raw x "
                      "mirrored (94 - x) for direction -1"}


# ---------------------------------------------------------------- load (dashboard side)
def load_manifest(bundle: Path = BUNDLE_DIR, verify: bool = True) -> Dict[str, Any]:
    """Manifest of the bundle; with verify, every output file must match its sha256."""
    bundle = Path(bundle)
    mpath = bundle / "manifest.json"
    if not mpath.exists():
        raise BundleError(f"Chưa có bundle: {bundle}. Chạy python scripts/build_dashboard_bundle.py")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man["git"].get("dirty") is not False:
        raise BundleError("bundle was built from a dirty tree")
    if verify:
        for name, want in man["outputs_sha256"].items():
            if sha256_of(bundle / name) != want:
                raise BundleError(f"bundle file {name} changed after build (sha256)")
    return man
