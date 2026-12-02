"""
Phase 3.5a: label-free baselines on the 3.4c weak labels.

WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.

Usage (venv active, from smartcoach-model/):
  python scripts/run_weak_baselines.py stage0
  python scripts/run_weak_baselines.py tabular  --out runs/weak_baselines_<stamp>
  python scripts/run_weak_baselines.py time-epoch
  python scripts/run_weak_baselines.py sequence --out <dir> --models lstm,cnnlstm --variants raw,resample32 --epochs N
  python scripts/run_weak_baselines.py summarize --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.features.sequence import load_feature_config
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
RESULTS = "results.jsonl"


def cfg():
    return load_config(ROOT / "configs" / "weak_baseline.yaml")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data(c, need_trajectories: bool):
    """Aligned ids, games, weak labels, T, split, keep-mask; trajectories when asked; feature cache."""
    data_cfg = load_config(ROOT / "configs" / "data.yaml")
    pkl = ROOT / c["possessions"]
    with open(pkl, "rb") as f:
        possessions = pickle.load(f)
    weak = wb.read_weak_labels(ROOT / c["weak_labels"]).set_index("possession_id")
    ids = [p.possession_id for p in possessions]
    missing = [i for i in ids if i not in weak.index]
    if missing or len(weak) != len(ids):
        raise ValueError(f"weak_labels.csv and pkl differ: {len(missing)} missing, {len(weak)} vs {len(ids)}")
    games = [p.game_id for p in possessions]
    if any(weak.loc[i, "game_id"] != g for i, g in zip(ids, games)):
        raise ValueError("game_id differs between pkl and weak_labels.csv")
    labels = weak.loc[ids, "label"].tolist()
    lengths = np.array([p.trajectory.shape[0] for p in possessions])
    split_games = wb.split_games(games, [data_cfg["train_ratio"], data_cfg["val_ratio"], data_cfg["test_ratio"]],
                                 data_cfg["seed"])
    split = wb.split_column(games, split_games)
    if c["exclude_annotated"]:
        missing_src = wb.missing_annotated_sources(c["annotated_sources"], ROOT)
        if missing_src:
            raise SystemExit(f"exclude_annotated is on but these sources are missing: {missing_src}")
    excluded = wb.annotated_ids(c["annotated_sources"], ROOT)
    keep = wb.exclusion_mask(ids, excluded, c["exclude_annotated"])
    source_sha = {f: sha256(ROOT / f) for f in wb.annotated_source_files(c["annotated_sources"])
                  if (ROOT / f).exists()}

    features_cfg = load_feature_config()
    names = features_cfg["possession_features"]
    cache = ROOT / c["feature_cache"]
    digest = sha256(pkl)
    X = None
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["sha"]) == digest and list(z["names"]) == names:
            X = z["X"]
    if X is None:
        t0 = time.perf_counter()
        X = wb.compute_feature_table([p.trajectory for p in possessions], names, features_cfg["fps"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, names=np.array(names), sha=np.array(digest))
        print(f"features computed in {time.perf_counter() - t0:.1f} s -> {cache}")
    traj = [p.trajectory for p in possessions] if need_trajectories else None
    return {
        "ids": np.array(ids), "games": np.array(games), "labels": np.array(labels), "T": lengths,
        "split": split, "split_games": split_games, "excluded": excluded, "keep": keep, "X": X,
        "feature_names": names, "traj": traj, "pkl_sha": digest, "excluded_source_sha256": source_sha,
    }


def mode_arrays(d, class_names):
    """Per split: row indices kept for this mode (excluded ids and, in C4, ambiguous dropped) and labels."""
    y_all = wb.encode_labels(d["labels"], class_names)
    rows = {s: np.where((d["split"] == s) & d["keep"] & (y_all >= 0))[0] for s in wb.SPLITS}
    return rows, {s: y_all[r] for s, r in rows.items()}


def append_result(out: Path, row: dict) -> None:
    if not (out / RESULTS).exists():
        (out / RESULTS).write_text(f"# {wb.WEAK_ONLY_BANNER}\n", encoding="utf-8")
    with open(out / RESULTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def flat(row_meta: dict, res: dict, class_names) -> dict:
    return {
        **row_meta,
        "val_macro_f1": res["val"]["macro_f1"], "val_acc": res["val"]["accuracy"],
        "test_macro_f1": res["test"]["macro_f1"], "test_acc": res["test"]["accuracy"],
        **{f"test_f1_{n}": res["test"]["per_class"][n]["f1"] for n in class_names},
        "test_confusion": res["test"]["confusion_matrix"], "class_names": list(class_names),
        "n_params": res["n_params"], "seconds": res["seconds"], "best_epoch": res["best_epoch"],
    }


# ------------------------------------------------------------------ commands

def cmd_stage0(c, args):
    print(wb.WEAK_ONLY_BANNER)
    src = c["annotated_sources"]
    sheet, matches = ROOT / src["stage2_sheet"], ROOT / src["stage2_matches"]
    if sheet.exists() and matches.exists():
        print("Stage 2 table:", src["stage2_sheet"])
        print(json.dumps(wb.stage2_sheet_report(sheet, matches, src["min_iou"]), ensure_ascii=False, indent=2))
    else:
        print("Stage 2 table or matching file not found")
    d = load_data(c, need_trajectories=False)
    print("split games:", {s: len(g) for s, g in d["split_games"].items()},
          "possessions:", {s: int((d["split"] == s).sum()) for s in wb.SPLITS})
    print("exclude_annotated:", c["exclude_annotated"])
    ids = d["ids"]
    for name, s in list(d["excluded"].items()) + [("union", set().union(*d["excluded"].values()))]:
        hit = np.isin(ids, list(s))
        print(f"  {name}: ids={len(s)} found_in_pipeline={int(hit.sum())} per split:",
              {sp: int((hit & (d['split'] == sp)).sum()) for sp in wb.SPLITS})
    for mode, names in c["modes"].items():
        rows, y = mode_arrays(d, names)
        print(mode, "kept per split:", {s: len(r) for s, r in rows.items()},
              "train class counts:", np.bincount(y["train"], minlength=len(names)).tolist())


def fit_ids(d, rows):
    """Possession ids each model is fitted (train) and selected (val) on."""
    return {"train": d["ids"][rows["train"]].tolist(), "val": d["ids"][rows["val"]].tolist()}


def run_info(c, d, mode, class_names, **extra):
    return {"data_label": wb.WEAK_ONLY_BANNER, "mode": mode, "class_names": list(class_names),
            "exclude_annotated": bool(c["exclude_annotated"]),
            "excluded_ids_per_source": {k: len(v) for k, v in d["excluded"].items()},
            "excluded_ids_union": len(set().union(*d["excluded"].values())) if d["excluded"] else 0,
            "excluded_source_sha256": d.get("excluded_source_sha256", {}),
            "pkl_sha": d["pkl_sha"], **extra}


def cmd_tabular(c, args):
    out = Path(args.out)
    commit = wb.require_clean_tree() if args.require_clean else wb.git_state()
    if (out / RESULTS).exists():
        raise SystemExit(f"{out / RESULTS} exists; use a new --out directory (each run reads test once).")
    out.mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(wb.WEAK_ONLY_BANNER + "\n", encoding="utf-8")
    (out / wb.GIT_COMMIT_FILE).write_text(commit + "\n", encoding="utf-8")
    print(f"git: {commit}")
    d = load_data(c, need_trajectories=False)
    model_cfgs = {m: load_config(ROOT / "configs" / f"model_{m}.yaml") for m in ("logreg", "xgboost")}
    sets = wb.feature_sets(d["feature_names"], c["circular14"])
    col = {n: i for i, n in enumerate(d["feature_names"])}
    plan = [("majority", "all21"), ("logreg", "T_only"), ("xgboost", "T_only")]
    plan += [(m, fs) for fs in ("circular14", "noncircular7", "all21") for m in ("logreg", "xgboost")]
    t_start = time.perf_counter()
    for mode, class_names in c["modes"].items():
        rows, y = mode_arrays(d, class_names)
        chance = {}
        prior = np.bincount(y["train"], minlength=len(class_names)) / len(y["train"])
        for s in ("val", "test"):
            chance[s] = wb.chance_macro_f1(y[s], len(class_names), prior, c["chance"]["n_draws"], c["chance"]["seed"])
        append_result(out, {"kind": "chance", "mode": mode, **{f"{s}_{k}": v for s in chance for k, v in chance[s].items()}})
        print(mode, "chance:", json.dumps(chance))
        jobs = [(m, fs, None) for m, fs in plan]
        ctrl = c["shuffled_label_control"]
        jobs.append((ctrl["model"], ctrl["features"], ctrl["permutation_seed"]))
        for model, fs, perm in jobs:
            if fs == "T_only":
                X = {s: wb.t_only_matrix(d["T"][r]) for s, r in rows.items()}
            else:
                X = {s: d["X"][r][:, [col[n] for n in sets[fs]]] for s, r in rows.items()}
            for seed in c["seeds"]:
                tag = f"{mode}_{model}_{fs}{'_shuffledlabels' if perm is not None else ''}_s{seed}"
                names = ["T"] if fs == "T_only" else sets[fs]
                wb.write_provenance(out / "runs" / tag, fit_ids(d, rows),
                                    run_info(c, d, mode, class_names, model=model, features=fs, feature_names=names,
                                             seed=seed, permute_train_seed=perm), commit)
                res = wb.run_tabular(model, X, y, class_names, seed, model_cfgs, out / "runs" / tag, perm,
                                     save_model=True)
                meta = {"kind": "control" if perm is not None else "model", "mode": mode, "model": model,
                        "features": fs + ("+shuffled_labels" if perm is not None else ""), "seed": seed,
                        "n_features": X["train"].shape[1], "run_dir": str(out / "runs" / tag)}
                append_result(out, flat(meta, res, class_names))
                print(f"{tag}: val {res['val']['macro_f1']:.4f} test {res['test']['macro_f1']:.4f} ({res['seconds']:.1f}s)")
    print(f"tabular total {time.perf_counter() - t_start:.1f} s")


def sequence_datasets(d, class_names, variant, steps, include_test=True):
    rows, y = mode_arrays(d, class_names)
    rs = steps if variant == "resample32" else None
    return {s: (wb.WeakSequenceDataset([d["traj"][i] for i in rows[s]], y[s], rs)
                if (s != "test" or include_test) else None) for s in wb.SPLITS}


def cmd_time_epoch(c, args):
    """One train epoch + one val pass per model/variant on seed 42; the test split is not built."""
    import torch  # noqa: F401
    d = load_data(c, need_trajectories=True)
    sc = c["sequence"]
    train_cfg = load_config(ROOT / "configs" / "train.yaml")
    feats = load_feature_config()
    class_names = c["modes"][c["main_mode"]]
    for variant in ("raw", "resample32"):
        ds = sequence_datasets(d, class_names, variant, sc["resample_steps"], include_test=False)
        for model in ("lstm", "cnnlstm"):
            mc = load_config(ROOT / "configs" / f"model_{model}.yaml")
            tmp = ROOT / "runs" / "weak_baseline_cache" / f"timing_{model}_{variant}"
            tr = wb.build_trainer(model, mc, feats, train_cfg, class_names, ds, 42, 1, sc["patience"], sc["batch_size"], tmp)
            t0 = time.perf_counter()
            tr.train_epoch()
            t1 = time.perf_counter()
            tr.validate()
            t2 = time.perf_counter()
            print(f"{model} {variant}: train epoch {t1 - t0:.1f} s, val pass (orig+shuffled) {t2 - t1:.1f} s, "
                  f"epoch total {t2 - t0:.1f} s")


def cmd_sequence(c, args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load_data(c, need_trajectories=True)
    sc = c["sequence"]
    train_cfg = load_config(ROOT / "configs" / "train.yaml")
    feats = load_feature_config()
    mode = c["main_mode"]
    class_names = c["modes"][mode]
    epochs_map = dict(kv.split("=") for kv in args.epochs.split(",")) if "=" in args.epochs else None
    for variant in args.variants.split(","):
        ds = sequence_datasets(d, class_names, variant, sc["resample_steps"])
        for model in args.models.split(","):
            mc = load_config(ROOT / "configs" / f"model_{model}.yaml")
            epochs = int(epochs_map[f"{model}:{variant}"]) if epochs_map else int(args.epochs)
            for seed in c["seeds"]:
                tag = f"{mode}_{model}_{variant}_s{seed}"
                run_dir = out / "runs" / tag
                tr = wb.build_trainer(model, mc, feats, train_cfg, class_names, ds, seed, epochs, sc["patience"],
                                      sc["batch_size"], run_dir)
                t0 = time.perf_counter()
                tr.fit()
                seconds = time.perf_counter() - t0
                test = tr.test()
                best = max(tr.history, key=lambda r: r[tr.selection_metric])
                val = {"macro_f1": best["val_macro_f1"], "accuracy": best["val_acc"]}
                n_params = sum(p.numel() for p in tr.model.parameters())
                res = {"val": val, "test": test, "seconds": seconds, "n_params": n_params, "best_epoch": test["best_epoch"]}
                meta = {"kind": "model", "mode": mode, "model": model, "features": f"perframe54_{variant}", "seed": seed,
                        "epochs_cap": epochs, "epochs_run": len(tr.history), "run_dir": str(run_dir)}
                append_result(out, flat(meta, res, class_names))
                print(f"{tag}: epochs {len(tr.history)}/{epochs} best {test['best_epoch']} val {val['macro_f1']:.4f} "
                      f"test {test['macro_f1']:.4f} ({seconds:.0f}s)", flush=True)
                if seconds > sc["max_minutes_per_run"] * 60:
                    print(f"WARNING: {tag} exceeded {sc['max_minutes_per_run']} min", flush=True)


def ms(series):
    """mean ± sample std (ddof=1) over seeds."""
    return f"{series.mean():.4f}±{series.std(ddof=1):.4f}"


SEQUENCE_MODELS = ("lstm", "cnnlstm")


def queue_status(df):
    """Convergence of the sequence runs made by the queue: best epoch vs last epoch run."""
    seq = df[df["model"].isin(SEQUENCE_MODELS)].sort_values("job_id")
    print("\n## sequence runs from the queue: best epoch vs last epoch (selection by val_macro_f1_shuffled)")
    for _, r in seq.iterrows():
        last = int(r["epochs_run"])
        note = "chưa chắc hội tụ (best = last)" if int(r["best_epoch"]) == last else ""
        stop = "early stop" if last < int(r["epochs_cap"]) else ""
        print(f"  {r['job_id']:<34} epochs {last:>2}/{int(r['epochs_cap']):<2} best {int(r['best_epoch']):>2} "
              f"{stop:<10} train {r['seconds']:.0f} s  {note}")


def t_comparisons(df):
    """Raw vs resample32 at matched epochs (a: e8, b: e20) and the effect of the number of epochs."""
    seq = df[(df["model"] == "lstm") & (df["mode"] == "C5")]
    by = {fs.replace("perframe54_", ""): g.set_index("seed")["test_macro_f1"] for fs, g in seq.groupby("features")}
    print("\n## T comparisons, lstm C5 test macro-F1 (WEAK-LABEL ONLY); diff = first - second; std = sample std over seeds")
    for name, a, b in (("(a) T, matched e8", "raw_h64_e8", "resample32_h64_e8"),
                       ("(b) T, matched e20", "raw_h64_e20", "resample32_h64_e20"),
                       ("epochs, raw", "raw_h64_e20", "raw_h64_e8"),
                       ("epochs, resample32", "resample32_h64_e20", "resample32_h64_e8")):
        if a not in by or b not in by:
            print(f"  {name}: missing {a if a not in by else b}")
            continue
        x, y = by[a], by[b]
        d = (x - y).dropna()
        print(f"  {name}: {a} {ms(x)} vs {b} {ms(y)}; diff {x.mean() - y.mean():+.4f}; "
              f"per seed {', '.join(f'{s}:{v:+.4f}' for s, v in d.items())} "
              f"(paired std {d.std(ddof=1):.4f}); "
              f"|diff| {'>' if abs(x.mean() - y.mean()) > max(x.std(ddof=1), y.std(ddof=1)) else '<='} max seed std "
              f"{max(x.std(ddof=1), y.std(ddof=1)):.4f}")


def cmd_summarize(c, args):
    out = Path(args.out)
    rows = [json.loads(line) for line in open(out / RESULTS, encoding="utf-8") if not line.startswith("#")]
    chance = {r["mode"]: r for r in rows if r["kind"] == "chance"}
    # Sequence-model rows count only when made by the queue (they carry job_id); the older
    # runs (e.g. C5_lstm_raw_s42, which read test twice) stay out of the table.
    dropped = [r for r in rows if r["kind"] != "chance" and r.get("model") in SEQUENCE_MODELS and not r.get("job_id")]
    for r in dropped:
        print(f"excluded (not from the queue): {r['mode']} {r['model']} {r['features']} seed {r['seed']}")
    df = pd.DataFrame([r for r in rows if r["kind"] != "chance" and r not in dropped])
    print(f"# {wb.WEAK_ONLY_BANNER}\n# Diagnostic table, not for the paper. Tabular runs (06/11) cannot be traced "
          "exactly to a commit (dirty tree, no git_commit.txt). Feature sets differ between lstm (per-frame "
          "trajectories) and tabular models (per-possession features): numbers only, no ranking claim.")
    if "job_id" in df:
        queue_status(df[df["job_id"].notna()])
    w = c["warnings"]
    for mode, class_names in c["modes"].items():
        sub = df[df["mode"] == mode]
        if sub.empty:
            continue
        table = []
        for (model, fs), g in sub.groupby(["model", "features"], sort=False):
            table.append({
                "model": model, "features": fs, "mode": mode, "n_seeds": len(g),
                "val_macro_f1": ms(g["val_macro_f1"]), "test_macro_f1": ms(g["test_macro_f1"]),
                "test_acc": ms(g["test_acc"]),
                **{f"test_f1_{n}": ms(g[f"test_f1_{n}"]) for n in class_names},
                "n_params": "n/a" if g["n_params"].isna().all() else int(g["n_params"].iloc[0]),
                "seconds": ms(g["seconds"]),
                "_val": g["val_macro_f1"].mean(), "_test": g["test_macro_f1"].mean(), "_kind": g["kind"].iloc[0],
            })
        t = pd.DataFrame(table)
        path = out / f"compare_{mode}.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(f"# {wb.WEAK_ONLY_BANNER}\n")
            t.drop(columns=["_val", "_test", "_kind"]).to_csv(f, index=False)
        print(f"\n# {wb.WEAK_ONLY_BANNER}\n## compare {mode} ({path.name}); mean±std over seeds; selection by val only")
        print(t.drop(columns=["_val", "_test", "_kind"]).to_string(index=False))
        ch = chance[mode]
        print(f"chance macro-F1 (max of uniform/stratified/majority): val {ch['val_chance']:.4f} test {ch['test_chance']:.4f} "
              f"[uniform {ch['test_uniform']:.4f}, stratified {ch['test_stratified']:.4f}, majority {ch['test_majority']:.4f}]")
        # warnings
        models = t[t["_kind"] == "model"]
        best = models.loc[models["_test"].idxmax()]
        for _, tr_ in models[models["features"] == "T_only"].iterrows():
            t_only = tr_["_test"]
            print(f"[warn i] {tr_['model']} T-only test macro-F1 {t_only:.4f} vs best {best['_test']:.4f} "
                  f"({best['model']}/{best['features']}); ratio {t_only / best['_test']:.3f} -> "
                  + ("T giải thích phần lớn" if t_only >= w["t_only_share"] * best["_test"] else "below threshold"))
        for m in ("logreg", "xgboost"):
            nc = models[(models.model == m) & (models.features == "noncircular7")]["_test"].iloc[0]
            cc = models[(models.model == m) & (models.features == "circular14")]["_test"].iloc[0]
            flag = "model chủ yếu học lại đầu vào luật" if nc < cc - w["circular_gap"] else "below threshold"
            print(f"[warn ii] {m}: noncircular7 {nc:.4f} vs circular14 {cc:.4f} (gap {cc - nc:.4f}) -> {flag}")
        ctrl = t[t["_kind"] == "control"].iloc[0]
        cg = sub[sub["kind"] == "control"]
        for s, v in (("val", ctrl["_val"]), ("test", ctrl["_test"])):
            lim = ch[f"{s}_chance"] + c["chance"]["margin"]
            per = ", ".join(f"{x:.4f}" for x in cg[f"{s}_macro_f1"])
            print(f"[warn iii] shuffled-label control {s} macro-F1 mean {v:.4f} (seeds {per}) vs chance+{c['chance']['margin']} "
                  f"= {lim:.4f} -> " + ("LỖI PIPELINE (rò rỉ)" if (cg[f"{s}_macro_f1"] > lim).any() else "OK ~ chance"))
        if True:  # every mode; top-3 chosen by VAL, never by test
            top = models.sort_values("_val", ascending=False).head(3)
            print(f"\n## top-3 by mean VAL macro-F1 ({mode}); TEST confusion summed over seeds (rows=true, cols=pred)")
            for _, r in top.iterrows():
                g = sub[(sub.model == r["model"]) & (sub.features == r["features"])]
                cm = np.sum([np.array(x) for x in g["test_confusion"]], axis=0)
                cmdf = pd.DataFrame(cm, index=class_names, columns=class_names)
                print(f"\n{r['model']} / {r['features']} (val {r['_val']:.4f}, test {r['_test']:.4f}, seeds {len(g)})")
                print(cmdf.to_string())
                for n in ("ambiguous", "isolation"):
                    if n in class_names:
                        i = class_names.index(n)
                        rec = cm[i, i] / max(cm[i].sum(), 1)
                        prec = cm[i, i] / max(cm[:, i].sum(), 1)
                        print(f"  {n}: support {cm[i].sum()}, recall {rec:.3f}, precision {prec:.3f}")
                with open(out / f"confusion_{mode}_{r['model']}_{r['features']}.csv", "w", encoding="utf-8", newline="") as f:
                    f.write(f"# {wb.WEAK_ONLY_BANNER}\n")
                    cmdf.to_csv(f)
    t_comparisons(df)


COMPARE_FIELDS = ("val_macro_f1", "val_acc", "test_macro_f1", "test_acc", "test_confusion", "best_epoch")


def _row_key(r):
    return (r["kind"], r["mode"], r.get("model"), r.get("features"), r.get("seed"))


def compare_results(new_rows, ref_rows):
    """
    Rows of a rerun vs the same (kind, mode, model, features, seed) in a reference results.jsonl.
    Returns (n_compared, missing_in_ref, differences); chance rows compare every numeric field.
    """
    ref = {}
    for r in ref_rows:
        ref.setdefault(_row_key(r), r)
    compared, missing, diffs = 0, [], []
    for r in new_rows:
        k = _row_key(r)
        if k not in ref:
            missing.append(k)
            continue
        compared += 1
        fields = COMPARE_FIELDS if r["kind"] != "chance" else [f for f in r if f not in ("kind", "mode")]
        for f in fields:
            if r.get(f) != ref[k].get(f):
                diffs.append({"key": k, "field": f, "new": r.get(f), "ref": ref[k].get(f)})
    return compared, missing, diffs


def _read_rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip() and not line.startswith("#")]


def cmd_compare(c, args):
    """Saved results only (no split is read): rerun --out vs --ref, field by field."""
    # sequence models are not part of the tabular rerun
    new_rows = [r for r in _read_rows(Path(args.out) / RESULTS) if r.get("model") not in SEQUENCE_MODELS]
    ref_rows = [r for r in _read_rows(Path(args.ref) / RESULTS) if r.get("model") not in SEQUENCE_MODELS]
    n, missing, diffs = compare_results(new_rows, ref_rows)
    print(f"# {wb.WEAK_ONLY_BANNER}\n# second test read of the same configurations; not used to choose anything")
    print(f"compared rows: {n}; rows of the rerun absent from the reference: {len(missing)}; "
          f"reference rows: {len(ref_rows)}; rerun rows: {len(new_rows)}")
    for k in missing:
        print("  missing in reference:", k)
    if not diffs and not missing and n == len(ref_rows):
        print("xác nhận tái lập, không có thông tin mới")
        return
    print(f"LỆCH: {len(diffs)} field(s) differ")
    for x in diffs:
        print(f"  {x['key']} {x['field']}: rerun {x['new']} vs 3.5a {x['ref']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["stage0", "tabular", "time-epoch", "sequence", "summarize", "compare"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default="runs/weak_baselines_35a", help="compare: reference output directory")
    ap.add_argument("--require-clean", action="store_true",
                    help="tabular: refuse to run unless the working tree is a clean commit")
    ap.add_argument("--models", default="lstm,cnnlstm")
    ap.add_argument("--variants", default="raw,resample32")
    ap.add_argument("--epochs", default="20", help="an int, or model:variant=N,... per combination")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    c = cfg()
    if args.command in ("tabular", "sequence", "summarize", "compare") and args.out is None:
        if args.command != "tabular":
            ap.error("--out is required")
        args.out = str(ROOT / c["out_dir"] / f"weak_baselines_{datetime.now():%Y%m%d_%H%M%S}")
    {"stage0": cmd_stage0, "tabular": cmd_tabular, "time-epoch": cmd_time_epoch,
     "sequence": cmd_sequence, "summarize": cmd_summarize, "compare": cmd_compare}[args.command](c, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
