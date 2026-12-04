"""
SHAP for M4 (xgboost all21, C5) — KHÁM PHÁ. Plan: configs/shap_plan.yaml (committed before any SHAP value).

No retraining, no hyperparameter change, no predict call on the hand-labeled possessions. SHAP explains how
M4 imitates the 3.4c weak labels; it is not an explanation of real tactics and is not causal.

  python scripts/shap_m4.py compute --out outputs/shap/<run>
      Clean tree, out must be new and gitignored. Checks model.pkl sha256 against the committed hashes, builds
      set (a) weak test (n 1763) and set (b) E-main (n 217; ids only, from column in_E-main of the locked
      private join), and writes raw SHAP (interventional, background = 100 train rows) plus the
      tree_path_dependent sensitivity run, one parquet per set x seed. No label is read.
      Checks: additivity (shap), set (b) softmax(margin) == locked prob_* of outputs/3.5b/preds/M4_*,
      set (a) argmax counts == column sums of the saved test confusion matrix.

  python scripts/shap_m4.py analyze --run outputs/shap/<run>
      Clean tree. 3a-3d tables -> reports/shap/ (aggregates only), figures -> paper/figures/shap_*.png.
      3d reads the locked predictions (sha256 vs preds_manifest.json) and the hand labels of the locked join.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.training import weak_baselines as wb  # noqa: E402

PLAN = ROOT / "configs" / "shap_plan.yaml"
PRIVATE_JOIN = ROOT / "outputs/3.5b/private/joined_predictions_labels.parquet"
PREDS = ROOT / "outputs/3.5b/preds"
REPORT_DIR = ROOT / "reports" / "shap"
FIG_DIR = ROOT / "paper" / "figures"
SETS = {"a": "a_weak_test", "b": "b_emain"}
SET_LABEL = {"a": "test nhãn weak (n=1763)", "b": "E-main (n=217)"}
CLASS_COLORS = {"pick_and_roll": "#257de0", "isolation": "#f47230", "motion_offense": "#00b894",
                "fast_break": "#f2a600"}   # dataviz reference palette, slots 1-4 (validated, light)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan():
    return yaml.safe_load(PLAN.read_text(encoding="utf-8"))


def run_dir(p, seed) -> Path:
    return ROOT / p["model"]["run_dir"].format(seed=seed)


def load_model(p, seed):
    rd = run_dir(p, seed)
    known = json.loads((ROOT / p["model"]["checkpoint_hashes"]).read_text(encoding="utf-8"))
    key = f"{rd.name}/{p['model']['file']}"
    got = sha256(rd / p["model"]["file"])
    if known.get(key) != got:
        raise SystemExit(f"NOT RUN: {key} sha256 {got} != committed {known.get(key)}")
    info = json.loads((rd / wb.RUN_INFO_FILE).read_text(encoding="utf-8"))
    with open(rd / p["model"]["file"], "rb") as f:
        model = pickle.load(f)
    return model, info, got


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def long_frame(ids, sv, ev, classes, names, set_key, seed):
    """sv [n, 21, C] -> one row per possession x class."""
    rows = []
    for k, c in enumerate(classes):
        df = pd.DataFrame(sv[:, :, k], columns=names)
        df.insert(0, "expected_value", float(ev[k]))
        df.insert(0, "class", c)
        df.insert(0, "pipe_id", ids)
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.insert(1, "set", set_key)
    out.insert(2, "seed", seed)
    return out


# ------------------------------------------------------------------ compute

def cmd_compute(args) -> int:
    import shap

    import run_weak_baselines as rwb

    p = plan()
    out = ROOT / args.out
    snap = wb.prepare_output_dir(out)     # clean tree, new, gitignored
    t0 = time.perf_counter()
    d = rwb.load_data(rwb.cfg(), need_trajectories=False)
    names = d["feature_names"]
    rows_a = np.where((d["split"] == "test") & d["keep"])[0]
    if len(rows_a) != p["datasets"]["a_weak_test"]["n_expected"]:
        raise SystemExit(f"NOT RUN: set a has {len(rows_a)} rows")
    join = pd.read_parquet(PRIVATE_JOIN, columns=["pipe_id", "in_E-main"])      # ids only, no label
    emain = join.loc[join["in_E-main"], "pipe_id"].tolist()
    index = {pid: i for i, pid in enumerate(d["ids"])}
    rows_b = np.array([index[x] for x in emain])
    if len(rows_b) != p["datasets"]["b_emain"]["n_expected"]:
        raise SystemExit(f"NOT RUN: set b has {len(rows_b)} rows")
    rows = {"a": rows_a, "b": rows_b}
    bgc = p["explainer"]["background"]
    train_rows = np.where((d["split"] == "train") & d["keep"])[0]
    rng = np.random.default_rng(bgc["seed"])
    bg_rows = np.sort(rng.choice(train_rows, bgc["n"], replace=False))
    bg = d["X"][bg_rows]
    for s in ("a", "b"):
        pd.DataFrame(d["X"][rows[s]], columns=names).assign(pipe_id=d["ids"][rows[s]]).to_parquet(
            out / f"features_{s}.parquet", index=False)
    manifest = json.loads((PREDS / "preds_manifest.json").read_text(encoding="utf-8"))
    info = {"banner": p["banner"], "git": snap, "created": datetime.now().isoformat(timespec="seconds"),
            "shap_version": shap.__version__, "plan_sha256": sha256(PLAN), "n": {s: int(len(r)) for s, r in rows.items()},
            "background_ids_sha256": hashlib.sha256("\n".join(d["ids"][bg_rows]).encode()).hexdigest(),
            "emain_ids_sha256": hashlib.sha256("\n".join(sorted(emain)).encode()).hexdigest(),
            "seeds": {}}
    for seed in p["model"]["seeds"]:
        model, rinfo, ck = load_model(p, seed)
        if rinfo["feature_names"] != names or rinfo["class_names"] != p["model"]["classes"]:
            raise SystemExit("NOT RUN: feature or class names differ from the plan / data")
        if rinfo["pkl_sha"] != d["pkl_sha"]:
            raise SystemExit("NOT RUN: possessions pkl differs from the run")
        fit = json.loads((run_dir(p, seed) / wb.FIT_IDS_FILE).read_text(encoding="utf-8"))
        if set(fit["train"]) != set(d["ids"][train_rows]):
            raise SystemExit("NOT RUN: train ids differ from the run's fit_ids.json")
        classes = rinfo["class_names"]
        ex = shap.TreeExplainer(model.booster, data=bg, feature_perturbation="interventional", model_output="raw")
        ex_pd = shap.TreeExplainer(model.booster, feature_perturbation="tree_path_dependent")
        sinfo = {"model_sha256": ck, "expected_value": [float(v) for v in ex.expected_value], "checks": {}}
        for s in ("a", "b"):
            X = d["X"][rows[s]]
            t = time.perf_counter()
            sv = np.asarray(ex.shap_values(X, check_additivity=True))
            secs = time.perf_counter() - t
            sv_pd = np.asarray(ex_pd.shap_values(X, check_additivity=True))
            ids = d["ids"][rows[s]]
            long_frame(ids, sv, ex.expected_value, classes, names, s, seed).to_parquet(
                out / f"shap_{s}_s{seed}.parquet", index=False)
            long_frame(ids, sv_pd, ex_pd.expected_value, classes, names, s, seed).to_parquet(
                out / f"shap_pathdep_{s}_s{seed}.parquet", index=False)
            proba = softmax(np.asarray(ex.expected_value)[None, :] + sv.sum(axis=1))
            chk = {"seconds": round(secs, 1)}
            if s == "b":
                f = PREDS / f"M4_xgboost_all21_s{seed}.parquet"
                if sha256(f) != manifest["files"][f.name]["sha256"]:
                    raise SystemExit(f"NOT RUN: {f.name} sha256 differs from preds_manifest.json")
                locked = pd.read_parquet(f).set_index("pipe_id").loc[ids, [f"prob_{c}" for c in classes]].to_numpy()
                chk["max_abs_diff_vs_locked_prob"] = float(np.abs(proba - locked).max())
                chk["argmax_equal_locked"] = bool((proba.argmax(1) == locked.argmax(1)).all())
            else:
                tm = json.loads((run_dir(p, seed) / wb.TEST_METRICS_FILE).read_text(encoding="utf-8"))
                cm_pred = np.asarray(tm["confusion_matrix"]).sum(axis=0).tolist()
                mine = np.bincount(proba.argmax(1), minlength=len(classes)).tolist()
                chk["pred_counts"] = mine
                chk["pred_counts_equal_saved_confusion"] = mine == cm_pred
            sinfo["checks"][s] = chk
            print(f"seed {seed} set {s}: {chk}")
        info["seeds"][str(seed)] = sinfo
    bad = [(sd, s) for sd, v in info["seeds"].items() for s, c in v["checks"].items()
           if not (c.get("pred_counts_equal_saved_confusion", True) and c.get("argmax_equal_locked", True)
                   and c.get("max_abs_diff_vs_locked_prob", 0) <= 1e-5)]
    info["checks_pass"] = not bad
    info["seconds_total"] = round(time.perf_counter() - t0, 1)
    info["files"] = {f.name: sha256(f) for f in sorted(out.glob("*.parquet"))}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("checks pass" if not bad else f"CHECK FAILED: {bad}", f"total {info['seconds_total']} s")
    return 0 if not bad else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--run", required=True)
    args = ap.parse_args()
    if args.cmd == "compute":
        sys.exit(cmd_compute(args))
    from shap_m4_analyze import cmd_analyze  # noqa: E402
    sys.exit(cmd_analyze(args))
