"""
Phase 3.5b: score the pre-registered models (docs/eval_preregistration.md) on the hand labels.

Usage (venv active, from smartcoach-model/), only after scripts/import_annotations.py wrote
manual_labels.csv and agreement.json with Fleiss kappa >= kappa_min:
  python scripts/evaluate_on_manual.py [--config configs/eval_manual.yaml] [--out runs/eval_manual_<stamp>]

Order of checks, before any prediction: hand labels present and valid (exit 2), output directory new
(exit 2), every model run has provenance and none of the hand-labeled possessions in its train/val
(exit 3). Each model is scored once on the hand labels; an existing output directory is refused.

--force-low-agreement (docs/eval_preregistration.md, Sửa đổi 1): skips only the Fleiss >= kappa_min check
(a missing Fleiss is still refused); every printed table and every output file is marked LOW AGREEMENT,
and the result is exploratory only. It still counts as the one scoring of each model on that label set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.config import load_config  # noqa: E402
from smartcoach.evaluation import manual_eval as me  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_runs(cfg):
    """(name, kind, seed, run_dir) for every model and seed; weak_rule has no run and no seed."""
    out = []
    for m in cfg["models"]:
        if m["kind"] == "weak_rule":
            out.append((m["name"], m["kind"], None, None))
            continue
        for s in cfg["seeds"]:
            out.append((m["name"], m["kind"], int(s), ROOT / m["run_dir"].format(seed=s)))
    return out


def predict_tabular(run_dir: Path, info, d, rows):
    with open(run_dir / "model.pkl", "rb") as f:
        model = pickle.load(f)
    names = info["feature_names"]
    if names == ["T"]:
        X = d["T"][rows].astype(np.float64).reshape(-1, 1)
    else:
        col = {n: i for i, n in enumerate(d["feature_names"])}
        X = d["X"][rows][:, [col[n] for n in names]]
    return [info["class_names"][i] for i in model.predict(X)]


def predict_sequence(run_dir: Path, info, d, rows, resample_steps):
    import torch
    from torch.utils.data import DataLoader

    from smartcoach.data.dataset import collate_fn
    from smartcoach.features.sequence import load_feature_config
    from smartcoach.training import weak_baselines as wb
    from smartcoach.training.callbacks import load_checkpoint

    ck = load_checkpoint(run_dir / "best.pt")
    cfg = ck["config"]
    class_names = info["class_names"]
    model = wb.build_sequence_model(cfg["model_name"], cfg["model"], load_feature_config(), len(class_names))
    model.load_state_dict(ck["model_state"])
    model.eval()
    steps = resample_steps if cfg.get("variant") == "resample32" else None
    ds = wb.WeakSequenceDataset([d["traj"][i] for i in rows], [0] * len(rows), steps)
    preds = []
    with torch.no_grad():
        for x, _y, _len, mask, _ctx in DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_fn):
            preds.extend(model(x, mask).argmax(dim=1).tolist())
    return [class_names[i] for i in preds]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "eval_manual.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--force-low-agreement", action="store_true",
                    help="run even if Fleiss kappa < kappa_min; every table is marked LOW AGREEMENT and the "
                         "result is exploratory only (docs/eval_preregistration.md, Sửa đổi 1)")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    cfg = load_config(args.config)

    # 1. hand labels: present, valid, kappa above threshold (or --force-low-agreement)
    try:
        manual, agreement = me.load_manual_labels(ROOT / cfg["manual_labels"], ROOT / cfg["agreement"],
                                                  cfg["kappa_min"], allow_low_agreement=args.force_low_agreement)
    except (me.ManualLabelsMissing, me.ManualLabelsInvalid) as e:
        print(f"NOT RUN: {e}")
        return 2
    banner = me.low_agreement_banner(agreement, cfg["kappa_min"]) \
        if me.is_low_agreement(agreement, cfg["kappa_min"]) else None
    if banner:
        print(f"### {banner}")
    out = Path(args.out) if args.out else ROOT / cfg["out_dir"] / f"eval_manual_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        print(f"NOT RUN: {out} exists; each model is scored once on the hand labels.")
        return 2

    # 2. provenance of every run, before any prediction
    runs = model_runs(cfg)
    infos = {}
    try:
        for name, kind, seed, run_dir in runs:
            if run_dir is not None:
                infos[(name, seed)] = me.check_not_in_training(manual["possession_id"], run_dir)
    except me.TrainingOverlap as e:
        print(f"NOT RUN: {e}")
        return 3

    # 3. data and predictions
    import run_weak_baselines as rwb

    wc = rwb.cfg()
    d = rwb.load_data(wc, need_trajectories=any(k == "sequence" for _, k, _, _ in runs))
    index = {pid: i for i, pid in enumerate(d["ids"])}
    unknown = [p for p in manual["possession_id"] if p not in index]
    if unknown:
        print(f"NOT RUN: {len(unknown)} hand-labeled possession(s) not in the pipeline, e.g. {unknown[:5]}")
        return 2
    rows = np.array([index[p] for p in manual["possession_id"]])
    if (d["games"][rows] != manual["game_id"].to_numpy()).any():
        print("NOT RUN: game_id of manual_labels.csv differs from the pipeline")
        return 2
    predictions = {}
    for name, kind, seed, run_dir in runs:
        if kind == "weak_rule":
            predictions[(name, seed)] = d["labels"][rows].tolist()
        elif kind == "tabular":
            predictions[(name, seed)] = predict_tabular(run_dir, infos[(name, seed)], d, rows)
        else:
            predictions[(name, seed)] = predict_sequence(run_dir, infos[(name, seed)], d, rows,
                                                         wc["sequence"]["resample_steps"])

    # 4. weights (P1 only)
    weights, weight_info = None, {"used": False}
    key_path = ROOT / cfg["weighting"]["key_csv"]
    if cfg["source"] == "P1" and key_path.exists():
        edges = load_config(ROOT / "configs" / "labeling.yaml")["annotation"]["t_bin_edges"]
        key = pd.read_csv(key_path, usecols=["possession_id", "weak_label", "T_bin"], dtype=str, encoding="utf-8")
        sample = manual[["possession_id"]].merge(key, on="possession_id", how="left")
        if sample["weak_label"].isna().any():
            print("NOT RUN: hand-labeled possessions missing from key.csv")
            return 2
        population = pd.DataFrame({"weak_label": d["labels"],
                                   "T_bin": (np.digitize(d["T"], edges) - 1).astype(str)})
        weights, weight_info = me.poststrat_weights(sample, population, cfg["weighting"]["cells"])
        weight_info["used"] = True

    split_of_game = {g: s for s, gs in d["split_games"].items() for g in gs}
    b = cfg["bootstrap"]
    results = me.evaluate_all(manual, predictions, split_of_game, b["n"], b["seed"], b["level"], weights)

    pred_df = manual[["possession_id", "game_id", "label", "unanimous"]].copy()
    for (name, seed), p in predictions.items():
        pred_df[f"{name}" + ("" if seed is None else f"_s{seed}")] = p
    info = {
        "preregistration": "docs/eval_preregistration.md", "source": cfg["source"],
        "manual_labels_sha256": _sha(ROOT / cfg["manual_labels"]), "n_manual": int(len(manual)),
        "other_share": float((manual["label"] == me.OTHER).mean()),
        "label_counts": manual["label"].value_counts().to_dict(),
        "human_kappa": me.human_kappa(agreement), "weighting": weight_info,
        "subset_n": {k: int(v.sum()) for k, v in me.subsets(manual, split_of_game).items()},
        "runs": {f"{n}_s{s}": {"run_dir": str(rd), "git_commit": (rd / "git_commit.txt").read_text(encoding="utf-8").strip()
                               if (rd / "git_commit.txt").exists() else None}
                 for n, k, s, rd in runs if rd is not None},
        "bootstrap": b, "kappa_min": cfg["kappa_min"], "force_low_agreement": bool(args.force_low_agreement),
        "agreement_flag": me.LOW_AGREEMENT if banner else None,
    }
    write_outputs(out, results, pred_df, info, banner)
    print_tables(info, results, banner)
    print(f"-> {out}")
    return 0


def _flag(df: pd.DataFrame, banner) -> pd.DataFrame:
    """LOW AGREEMENT as the first column of a table when banner is set."""
    if banner:
        df = df.copy()
        df.insert(0, "agreement_flag", me.LOW_AGREEMENT)
    return df


def write_outputs(out: Path, results, pred_df: pd.DataFrame, info, banner=None) -> None:
    """metrics.csv, summary.csv, confusion.json, predictions.csv, info.json; every one marked when banner is set."""
    out.mkdir(parents=True)
    if banner:
        (out / me.LOW_AGREEMENT_FILE).write_text(banner + "\n", encoding="utf-8")
    flat = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion"} for r in results])
    _flag(flat, banner).to_csv(out / "metrics.csv", index=False, encoding="utf-8")
    _flag(me.summarize_over_seeds(results), banner).to_csv(out / "summary.csv", index=False, encoding="utf-8")
    conf = [{k: r[k] for k in ("model", "seed", "subset", "scheme", "weighting", "confusion") if k in r}
            for r in results]
    if banner:
        conf = [{"agreement_flag": me.LOW_AGREEMENT, **c} for c in conf]
    with open(out / "confusion.json", "w", encoding="utf-8") as f:
        json.dump(conf, f, ensure_ascii=False, indent=1)
    _flag(pred_df, banner).to_csv(out / "predictions.csv", index=False, encoding="utf-8")
    if banner:
        info = {"agreement_flag": me.LOW_AGREEMENT, "agreement_banner": banner, **info}
    (out / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def print_tables(info, results, banner=None) -> None:
    """The two printed tables; each is preceded and followed by the LOW AGREEMENT banner when set."""
    tables = [json.dumps({k: info[k] for k in ("source", "n_manual", "other_share", "human_kappa", "subset_n")},
                         ensure_ascii=False, indent=2),
              _flag(me.summarize_over_seeds(results), banner).to_string(index=False)]
    for t in tables:
        if banner:
            print(f"### {banner}")
        print(t)
        if banner:
            print(f"### {me.LOW_AGREEMENT}")


if __name__ == "__main__":
    sys.exit(main())
