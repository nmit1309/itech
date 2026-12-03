"""
Phase 3.5b B1-B3: one-time evaluation on the hand-labeled Stage 2 table, one annotator.

Follows docs/eval_preregistration.md, Sửa đổi 2 (commit 3d61db8). Two steps:

  python scripts/evaluate_stage2_single.py predict --single-annotator
      Reads only possession_id / game_id / suggested_tactic of the raw sheet (no hand label). Refuses a
      dirty tree, an existing preds_dir, a checkpoint whose sha256 differs from the committed hash files,
      and a run with a matched possession in train/val. Predicts (label + probabilities) for every matched
      possession (229, unclear included), writes one parquet per model x seed, chmods it read-only and
      records sha256 in preds_manifest.json. This is the one call of each model on the hand-labeled
      possessions.

  python scripts/evaluate_stage2_single.py score --single-annotator
      Verifies every prediction file against preds_manifest.json first, then reads the hand labels and
      computes all metrics from the frozen predictions (no model is loaded). Refuses an existing output dir.

Every output file and table carries single_annotator=true and TẠM THỜI. --single-annotator is required;
--force-low-agreement does not exist here (Sửa đổi 2 point 4).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import stat
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.config import load_config  # noqa: E402
from smartcoach.evaluation import manual_eval as me  # noqa: E402
from smartcoach.training import weak_baselines as wb  # noqa: E402

UNCLEAR = "unclear"
MANIFEST = "preds_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def model_runs(cfg):
    """(name, group, kind, seed, run_dir) for every model and seed."""
    out = []
    for m in cfg["models"]:
        if "run_dir" not in m:
            out.append((m["name"], m["group"], m["kind"], None, None))
            continue
        for s in cfg["seeds"]:
            out.append((m["name"], m["group"], m["kind"], int(s), ROOT / m["run_dir"].format(seed=s)))
    return out


def pred_name(name, seed) -> str:
    return name + ("" if seed is None else f"_s{seed}")


def matched_rows(cfg):
    """The 229 matched possessions from id columns only (3.4d matching, IoU >= min_iou)."""
    src = load_config(ROOT / "configs" / "weak_baseline.yaml")["annotated_sources"]
    merged = wb.match_stage2_sheet(ROOT / cfg["raw_sheet"], ROOT / src["stage2_matches"], src["min_iou"])
    m = merged.loc[merged["matched"], ["possession_id", "game_id", "pipe_id", "iou"]]
    return m.rename(columns={"possession_id": "stage1_id"}).reset_index(drop=True)


# ---------------------------------------------------------------- predict

def predict_tabular(run_dir: Path, info, d, rows):
    with open(run_dir / "model.pkl", "rb") as f:
        model = pickle.load(f)
    names = info["feature_names"]
    if names == ["T"]:
        X = d["T"][rows].astype(np.float64).reshape(-1, 1)
    else:
        col = {n: i for i, n in enumerate(d["feature_names"])}
        X = d["X"][rows][:, [col[n] for n in names]]
    proba = np.asarray(model.predict_proba(X), dtype=float)
    return [info["class_names"][i] for i in proba.argmax(axis=1)], proba


def predict_sequence(run_dir: Path, info, d, rows, resample_steps):
    import torch
    from torch.utils.data import DataLoader

    from smartcoach.data.dataset import collate_fn
    from smartcoach.features.sequence import load_feature_config
    from smartcoach.training.callbacks import load_checkpoint

    ck = load_checkpoint(run_dir / "best.pt")
    ccfg = ck["config"]
    if ccfg.get("variant") != info.get("variant"):
        raise SystemExit(f"{run_dir}: checkpoint variant {ccfg.get('variant')} != run_info {info.get('variant')}")
    model = wb.build_sequence_model(ccfg["model_name"], ccfg["model"], load_feature_config(), len(info["class_names"]))
    model.load_state_dict(ck["model_state"])
    model.eval()
    steps = resample_steps if ccfg.get("variant") == "resample32" else None
    ds = wb.WeakSequenceDataset([d["traj"][i] for i in rows], [0] * len(rows), steps)
    probs = []
    with torch.no_grad():
        for x, _y, _len, mask, _ctx in DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_fn):
            probs.append(torch.softmax(model(x, mask), dim=1).numpy())
    proba = np.concatenate(probs)
    return [info["class_names"][i] for i in proba.argmax(axis=1)], proba


def cmd_predict(cfg, args) -> int:
    commit = wb.require_clean_tree()
    preds_dir = ROOT / cfg["preds_dir"]
    if preds_dir.exists():
        print(f"NOT RUN: {preds_dir} exists; each model is called once on the hand-labeled possessions.")
        return 2
    if sha256(ROOT / cfg["raw_sheet"]) != cfg["raw_sheet_sha256"]:
        print("NOT RUN: raw sheet sha256 differs from the config")
        return 2
    matched = matched_rows(cfg)
    known = {}
    for hf in cfg["checkpoint_hashes"]:
        known.update(json.loads((ROOT / hf).read_text(encoding="utf-8")))
    runs = model_runs(cfg)
    infos, ck_sha = {}, {}
    # 1. hashes and leak check, before any data or model is loaded
    for name, group, kind, seed, run_dir in runs:
        if run_dir is None:
            continue
        f = run_dir / ("model.pkl" if kind == "tabular" else "best.pt")
        key = f"{run_dir.name}/{f.name}"
        if key not in known:
            print(f"NOT RUN: no committed hash for {key}")
            return 3
        got = sha256(f)
        if got != known[key]:
            print(f"NOT RUN: {key} sha256 {got} != committed {known[key]}")
            return 3
        ck_sha[(name, seed)] = got
        try:
            infos[(name, seed)] = me.check_not_in_training(matched["pipe_id"], run_dir)
        except me.TrainingOverlap as e:
            print(f"NOT RUN: {e}")
            return 3
    # 2. data
    import run_weak_baselines as rwb

    wc = rwb.cfg()
    d = rwb.load_data(wc, need_trajectories=True)
    index = {pid: i for i, pid in enumerate(d["ids"])}
    missing = [p for p in matched["pipe_id"] if p not in index]
    if missing:
        print(f"NOT RUN: matched ids not in the pipeline: {missing[:5]}")
        return 2
    rows = np.array([index[p] for p in matched["pipe_id"]])
    if (d["games"][rows] != matched["game_id"].to_numpy()).any():
        print("NOT RUN: game_id differs between the sheet and the pipeline")
        return 2
    sheet = pd.read_csv(ROOT / cfg["raw_sheet"], usecols=["possession_id", "suggested_tactic"], dtype=str,
                        encoding="utf-8").set_index("possession_id")["suggested_tactic"].str.strip()
    # 3. one call per model x seed
    preds_dir.mkdir(parents=True)
    manifest = {"single_annotator": True, "flag": me.SINGLE_ANNOTATOR_BANNER, "git_commit": commit,
                "created": datetime.now().isoformat(timespec="seconds"), "n_possessions": int(len(matched)),
                "matched_pipe_ids_sha256": ids_sha(matched["pipe_id"]),
                "preregistration": "docs/eval_preregistration.md, Sửa đổi 2 (3d61db8)", "files": {}}
    for name, group, kind, seed, run_dir in runs:
        proba, classes = None, None
        if kind == "weak_rule":
            labels = d["labels"][rows].tolist()
        elif kind == "suggested_tactic":
            labels = sheet.reindex(matched["stage1_id"]).tolist()
        elif kind == "tabular":
            labels, proba = predict_tabular(run_dir, infos[(name, seed)], d, rows)
            classes = infos[(name, seed)]["class_names"]
        else:
            labels, proba = predict_sequence(run_dir, infos[(name, seed)], d, rows, wc["sequence"]["resample_steps"])
            classes = infos[(name, seed)]["class_names"]
        df = matched[["pipe_id", "stage1_id", "game_id"]].copy()
        df["model"], df["group"], df["seed"] = name, group, -1 if seed is None else seed
        df["pred"] = labels
        if proba is not None:
            for j, c in enumerate(classes):
                df[f"prob_{c}"] = proba[:, j]
        df["single_annotator"] = True
        path = preds_dir / f"{pred_name(name, seed)}.parquet"
        df.to_parquet(path, index=False)
        os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        manifest["files"][path.name] = {
            "sha256": sha256(path), "model": name, "group": group, "kind": kind, "seed": seed,
            "run_dir": None if run_dir is None else str(run_dir.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": ck_sha.get((name, seed)),
            "run_git_commit": None if run_dir is None else (run_dir / wb.GIT_COMMIT_FILE).read_text(encoding="utf-8").strip(),
        }
        print(f"{path.name}: {len(df)} predictions, {pd.Series(labels).value_counts().to_dict()}")
    mpath = preds_dir / MANIFEST
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(mpath, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    print(f"-> {preds_dir} ({len(manifest['files'])} files, read-only)  [{me.SINGLE_ANNOTATOR_BANNER}]")
    return 0


# ---------------------------------------------------------------- score

def load_frozen(cfg):
    preds_dir = ROOT / cfg["preds_dir"]
    manifest = json.loads((preds_dir / MANIFEST).read_text(encoding="utf-8"))
    frames = {}
    for fname, meta in manifest["files"].items():
        got = sha256(preds_dir / fname)
        if got != meta["sha256"]:
            raise SystemExit(f"NOT SCORED: {fname} sha256 {got} != manifest {meta['sha256']}")
        frames[(meta["model"], meta["seed"])] = pd.read_parquet(preds_dir / fname)
    return manifest, frames


def eval_sets(cfg, matched_ids):
    sets = load_config(ROOT / cfg["eval_sets"])["sets"]
    out = {}
    for name in ("E-all-matched", "E-careful", "E-fast", "E-unseen"):
        ids = list(sets[name]["pipe_ids"])
        if ids_sha(ids) != sets[name]["pipe_ids_sha256"]:
            raise SystemExit(f"NOT SCORED: id hash of {name} differs from configs/eval_sets_3.5b.yaml")
        if not set(ids) <= set(matched_ids):
            raise SystemExit(f"NOT SCORED: {name} has ids outside the matched possessions")
        out[name] = set(ids)
    return out


def chance_draws(true4, dist, n_draws, seed):
    """Macro-F1 (4 classes) of label-blind random predictions drawn from dist (E-main class shares)."""
    rng = np.random.default_rng(seed)
    t = me.encode(true4, me.TACTICS4)
    k = len(me.TACTICS4)
    vals = np.empty(n_draws)
    for i in range(n_draws):
        p = rng.choice(k, size=len(t), p=dist)
        vals[i] = float(me.scores_from_confusion(me.confusion(t, p, k))["macro_f1"])
    return vals


def md_table(df: pd.DataFrame, floatfmt="{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                         else ("" if isinstance(v, float) and not np.isfinite(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_score(cfg, args) -> int:
    out = Path(args.out) if args.out else ROOT / cfg["metrics_dir"]
    if out.exists():
        print(f"NOT SCORED: {out} exists")
        return 2
    if not wb.is_git_ignored(out):
        print(f"NOT SCORED: {out} is not gitignored (writing into it would make the tree dirty); "
              f"use an ignored path such as outputs/rescore/<name>")
        return 2
    commit = wb.require_clean_tree()   # recorded before any output is written
    manifest, frames = load_frozen(cfg)
    if sha256(ROOT / cfg["labels_file"]) != cfg["labels_sha256"]:
        print("NOT SCORED: labels file sha256 differs from the config")
        return 2
    labels = pd.read_parquet(ROOT / cfg["labels_file"])[["possession_id", "final_label", "row_order"]]
    audit = pd.read_parquet(ROOT / cfg["audit_file"])[["possession_id", "game_split", "fit_status"]]
    base = next(iter(frames.values()))[["pipe_id", "stage1_id", "game_id"]]
    base = base.merge(labels, left_on="stage1_id", right_on="possession_id", how="left").drop(columns="possession_id")
    base = base.merge(audit, left_on="stage1_id", right_on="possession_id", how="left").drop(columns="possession_id")
    if base["final_label"].isna().any():
        raise SystemExit("NOT SCORED: matched possessions without a hand label")
    true = np.where(base["final_label"] == UNCLEAR, me.OTHER, base["final_label"]).astype(object)  # Sửa đổi 2 pt 5
    sets = eval_sets(cfg, base["pipe_id"])
    pid = base["pipe_id"].to_numpy()
    masks = {name: np.isin(pid, list(ids)) for name, ids in sets.items()}
    masks["E-main"] = masks.pop("E-all-matched")
    masks["E-main_val_games"] = masks["E-main"] & (base["game_split"] == "val").to_numpy()
    masks["all229_5class"] = np.ones(len(base), dtype=bool)
    if masks["E-main"].sum() != 217:
        raise SystemExit(f"NOT SCORED: E-main has {masks['E-main'].sum()} possessions, expected 217")
    games = base["game_id"].to_numpy()
    b = cfg["bootstrap"]

    preds = {}
    for (model, seed), df in frames.items():
        df = df.set_index("pipe_id").reindex(pid)
        preds[(model, None if seed in (None, -1) else int(seed))] = df["pred"].to_numpy(dtype=object)
    group_of = {m["name"]: m["group"] for m in cfg["models"]}
    # reference baselines without a model: majority class of E-main (oracle prior)
    emain_true = true[masks["E-main"]]
    counts = pd.Series(emain_true).value_counts().reindex(me.TACTICS4, fill_value=0)
    majority = counts.idxmax()
    preds[("B_majority_Emain", None)] = np.full(len(base), majority, dtype=object)
    group_of["B_majority_Emain"] = "reference"

    rows = []
    for (model, seed), pr in preds.items():
        for subset, m in masks.items():
            scheme = "5class" if subset == "all229_5class" else "4class"
            r = me.evaluate_predictions(true[m], pr[m], games[m], scheme, b["n"], b["seed"], b["level"])
            classes = me.SCHEMES[scheme]
            if "macro_f1" in r:
                r["balanced_accuracy"] = me.balanced_accuracy(r, classes)
            rows.append({"single_annotator": True, "model": model, "group": group_of[model],
                         "seed": seed, "subset": subset, **r})
    dist = (counts / counts.sum()).to_numpy()
    chance = {}
    for subset, m in masks.items():
        if subset == "all229_5class":
            continue
        t4 = true[m][np.isin(true[m], me.TACTICS4)]
        v = chance_draws(t4, dist, cfg["chance"]["n_draws"], cfg["chance"]["seed"])
        chance[subset] = {"mean": float(v.mean()), "p2.5": float(np.quantile(v, 0.025)),
                          "p97.5": float(np.quantile(v, 0.975)), "n": int(len(t4))}

    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion"} for r in rows])
    summ = []
    for (model, subset), g in flat.groupby(["model", "subset"], sort=False):
        s = {"single_annotator": True, "model": model, "group": group_of[model], "subset": subset,
             "n": int(g["n"].iloc[0]), "n_games": int(g["n_games"].iloc[0]), "n_seeds": int(g["seed"].notna().sum()) or 1}
        for metric in ["macro_f1", "accuracy", "balanced_accuracy"] + [f"f1_{c}" for c in me.TACTICS4]:
            if metric in g:
                s[f"{metric}_mean"] = float(g[metric].mean())
                s[f"{metric}_sd"] = float(g[metric].std(ddof=1)) if g[metric].notna().sum() > 1 else float("nan")
        summ.append(s)
    summ = pd.DataFrame(summ)

    def seed_preds(model):
        return [preds[k] for k in sorted((k for k in preds if k[0] == model), key=lambda k: (k[1] is None, k[1]))]

    paired = []
    for kind, pairs in (("prompt_B3", cfg["pairs"]), ("exploratory", cfg["exploratory_pairs"])):
        for a, bb in pairs:
            for subset in ("E-main", "E-careful", "E-fast"):
                m = masks[subset]
                res = me.paired_bootstrap_macro_f1(true[m], [p[m] for p in seed_preds(a)], [p[m] for p in seed_preds(bb)],
                                                   games[m], b["n"], b["seed"], b["level"])
                paired.append({"single_annotator": True, "kind": kind, "A": a, "B": bb, "subset": subset,
                               "bootstrap_unit": "game", **res})
    paired = pd.DataFrame(paired)

    out.mkdir(parents=True)
    (out / "SINGLE_ANNOTATOR.txt").write_text(me.SINGLE_ANNOTATOR_BANNER + "\n", encoding="utf-8")
    flat.to_csv(out / "metrics.csv", index=False, encoding="utf-8")
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8")
    paired.to_csv(out / "paired.csv", index=False, encoding="utf-8")
    conf = [{"single_annotator": True, **{k: r[k] for k in ("model", "seed", "subset", "scheme", "confusion") if k in r}}
            for r in rows]
    (out / "confusion.json").write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding="utf-8")
    info = {"single_annotator": True, "flag": me.SINGLE_ANNOTATOR_BANNER, "git_commit": commit,
            "preds_manifest_sha256": sha256(ROOT / cfg["preds_dir"] / MANIFEST), "labels_sha256": cfg["labels_sha256"],
            "subset_n": {k: int(v.sum()) for k, v in masks.items()},
            "subset_n_games": {k: int(len(np.unique(games[v]))) for k, v in masks.items()},
            "unclear_handling": "unclear == other (Sửa đổi 2 point 5): excluded from 4class, merged with ambiguous in 5class",
            "emain_class_counts": counts.to_dict(), "majority_Emain_class": majority, "chance_by_Emain_distribution": chance,
            "bootstrap": b}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    # private per-possession join for part C (hand labels; gitignored)
    priv = Path(args.private_out) if getattr(args, "private_out", None) else ROOT / cfg["private_dir"]
    priv.mkdir(parents=True, exist_ok=True)
    join = base.copy()
    for subset, m in masks.items():
        join[f"in_{subset}"] = m
    for (model, seed), pr in preds.items():
        join[pred_name(model, seed)] = pr
    join["single_annotator"] = True
    join.to_parquet(priv / "joined_predictions_labels.parquet", index=False)
    print(f"[{me.SINGLE_ANNOTATOR_BANNER}]")
    show = summ[summ["subset"] == "E-main"][["model", "group", "n", "n_games", "n_seeds", "macro_f1_mean", "macro_f1_sd"]]
    print(show.to_string(index=False))
    print(f"-> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["predict", "score"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "eval_manual_35b.yaml"))
    ap.add_argument("--single-annotator", action="store_true",
                    help="required: one annotator, no Fleiss; every output marked single_annotator=true (Sửa đổi 2)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--private-out", default=None,
                    help="score: dir for the per-possession join (default: private_dir of the config, locked)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not args.single_annotator:
        print("NOT RUN: this label set has one annotator; pass --single-annotator (Sửa đổi 2 point 4).")
        return 2
    cfg = load_config(args.config)
    if cfg.get("single_annotator") is not True:
        print("NOT RUN: config is not a single-annotator config")
        return 2
    return cmd_predict(cfg, args) if args.step == "predict" else cmd_score(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
