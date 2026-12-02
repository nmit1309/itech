"""
Phase 3.5b B0: read-only check of the M1-M6 retrain with the corrected exclusion list.

WEAK-LABEL ONLY for every macro-F1 below. Reads saved results only (results.jsonl, progress csv,
test_metrics.json): no model is loaded, no test split is read, no hand label is read. The leak check
uses the evaluator's own check_not_in_training on pipeline ids from match_stage2_sheet (id columns only)
and on the E-main ids of configs/eval_sets_3.5b.yaml.

Usage: python scripts/check_b0_retrain.py [--out reports/3.5b-B0]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from smartcoach.config import load_config
from smartcoach.evaluation import manual_eval as me
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
TABULAR = {"M1": ("majority", "all21"), "M2": ("xgboost", "T_only"), "M4": ("xgboost", "all21"),
           "M5": ("xgboost", "noncircular7")}
EXPLORATORY = {"xgboost circular14 (khám phá)": ("xgboost", "circular14")}
OLD = {"tabular": "runs/weak_baselines_35b_rerun", "m6": "runs/stage35b_convergence"}
NEW = {"tabular": "runs/weak_baselines_35b_B0", "m6": "runs/stage35b_B0_convergence"}
M6_JOB = "C5_lstm_resample32_h64_e40_s{seed}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tabular_rows(out: str):
    rows = [json.loads(l) for l in (ROOT / out / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.startswith("{")]
    return {(r["model"], r["features"], r["seed"]): r for r in rows if r.get("kind") == "model" and r["mode"] == "C5"}


def m6_rows(out: str):
    res = {}
    for seed in SEEDS:
        run = ROOT / out / "runs" / M6_JOB.format(seed=seed)
        with open(run / "test_metrics.json", encoding="utf-8") as f:
            test = json.load(f)["macro_f1"]
        with open(run / "metrics_history.csv", encoding="utf-8") as f:
            hist = [r for r in csv.DictReader(l for l in f if not l.startswith("#"))]
        best = max(hist, key=lambda r: float(r["val_macro_f1_shuffled"]))
        res[seed] = {"test_macro_f1": test, "best_epoch": int(best["epoch"]), "epochs_done": len(hist),
                     "run_dir": str(run)}
    return res


def ms(values):
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/3.5b-B0")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# 3.5b B0: huấn luyện lại M1–M6 (WEAK-LABEL ONLY cho mọi macro-F1)", "",
             "Sinh bởi `scripts/check_b0_retrain.py`; chỉ đọc kết quả đã lưu, không nạp model, không đọc nhãn tay.", ""]

    # ---- weak test, old vs new
    lines += ["## Macro-F1 trên test nhãn weak (C5), cũ (3.5b-prep) và mới (B0)", "",
              "| Model | seed | cũ | mới | mới − cũ |", "|---|---|---|---|---|"]
    old_t, new_t = tabular_rows(OLD["tabular"]), tabular_rows(NEW["tabular"])
    summary = {}
    for name, (model, fs) in {**TABULAR, **EXPLORATORY}.items():
        o = [old_t[(model, fs, s)]["test_macro_f1"] for s in SEEDS]
        n = [new_t[(model, fs, s)]["test_macro_f1"] for s in SEEDS]
        for s, a, b in zip(SEEDS, o, n):
            lines.append(f"| {name} {model} {fs} | {s} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
        summary[name] = (o, n)
    old6, new6 = m6_rows(OLD["m6"]), m6_rows(NEW["m6"])
    for s in SEEDS:
        a, b = old6[s]["test_macro_f1"], new6[s]["test_macro_f1"]
        lines.append(f"| M6 lstm resample32 h64 | {s} | {a:.4f} (best {old6[s]['best_epoch']}/{old6[s]['epochs_done']}) "
                     f"| {b:.4f} (best {new6[s]['best_epoch']}/{new6[s]['epochs_done']}) | {b - a:+.4f} |")
    summary["M6"] = ([old6[s]["test_macro_f1"] for s in SEEDS], [new6[s]["test_macro_f1"] for s in SEEDS])
    lines += ["", "| Model | cũ mean ± sd | mới mean ± sd | Δ mean |", "|---|---|---|---|"]
    for name, (o, n) in summary.items():
        d = statistics.mean(n) - statistics.mean(o)
        lines.append(f"| {name} | {ms(o)} | {ms(n)} | {d:+.4f} |")
    lines.append("")
    lines.append("M3 (luật weak) không huấn luyện nên không có số mới. sd là ddof=1.")
    lines.append("")

    # ---- leak check
    c = load_config(ROOT / "configs/weak_baseline.yaml")
    src = c["annotated_sources"]
    merged = wb.match_stage2_sheet(ROOT / src["stage2_sheet_labeled"], ROOT / src["stage2_matches"], src["min_iou"])
    matched = set(merged.loc[merged["matched"], "pipe_id"])
    sets = load_config(ROOT / "configs/eval_sets_3.5b.yaml")["sets"]
    e_main = set(sets["E-all-matched"]["pipe_ids"])
    run_dirs = [ROOT / NEW["tabular"] / "runs" / f"C5_{m}_{fs}_s{s}" for m, fs in TABULAR.values() for s in SEEDS]
    run_dirs += [Path(new6[s]["run_dir"]) for s in SEEDS]
    lines += ["## Kiểm tra không rò (`manual_eval.check_not_in_training`)", "",
              f"- Possession khớp của bảng đã gán (kể cả unclear): {len(matched)}.",
              f"- E-main = E-all-matched (khớp, không unclear): {len(e_main)}, "
              f"theo lớp {sets['E-all-matched']['class_counts']}, {sets['E-all-matched']['n_games']} trận.",
              "", "| Run | commit | train | val | E-main trong train/val | 229 khớp trong train/val | kết quả |",
              "|---|---|---|---|---|---|---|"]
    ok = True
    for run in run_dirs:
        fit = json.loads((run / wb.FIT_IDS_FILE).read_text(encoding="utf-8"))
        used = set(fit["train"]) | set(fit["val"])
        try:
            me.check_not_in_training(e_main, run)
            me.check_not_in_training(matched, run)
            verdict = "qua"
        except me.TrainingOverlap as e:
            verdict, ok = f"RÒ: {e}", False
        commit = (run / wb.GIT_COMMIT_FILE).read_text(encoding="utf-8").strip()
        lines.append(f"| {run.name} | {commit} | {len(fit['train'])} | {len(fit['val'])} | {len(e_main & used)} "
                     f"| {len(matched & used)} | {verdict} |")
    lines.append("")

    # ---- checkpoint hashes
    lines += ["## Hash checkpoint (sha256)", "", "| Run | file | sha256 |", "|---|---|---|"]
    hashes = {}
    for run in run_dirs:
        f = run / ("model.pkl" if (run / "model.pkl").exists() else "best.pt")
        hashes[f"{run.name}/{f.name}"] = sha256(f)
        lines.append(f"| {run.name} | {f.name} | `{hashes[f'{run.name}/{f.name}']}` |")
    lines.append("")
    (out / "b0_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "checkpoint_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("LEAK CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
