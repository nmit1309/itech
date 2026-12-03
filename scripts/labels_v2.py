"""
Phase 3.5c supplement 2b/2c: label-cleaning sensitivity (preregistration, Sửa đổi 3 point 6). v1 stays the main result.

  python scripts/labels_v2.py build --filled <filled review_v2 sheet.csv> --source <human|ai_suggested|unknown>
      Checks the sheet against data/annotations/review_v2_key/ (same 36 ids, valid labels; blank only for the
      pha without a trajectory). labels_v2 = stage2_labels_v1 with the re-labeled rows replaced. A blank label is
      MISSING (not unclear): the v1 label stays and the row is logged with status=missing. Writes
      data/annotations/stage2_labels_v2.parquet (column review_v2_source on re-labeled rows) and
      data/annotations/labels_v2_changes.csv (one row per review id: old, new, status, changed, source).
      source != human: the labels are not a human re-label; v2 is then a sensitivity check of a non-human
      labeling only (flag in the summary). Refuses existing outputs. data/annotations/ is gitignored.

  python scripts/labels_v2.py score --out outputs/3.5b_v2/<name>
      Recomputes metrics on E-main-v2, E-annA-v2, E-annB-v2 (and v1 for side by side) from the 23 LOCKED
      prediction files; no model is loaded. Subset = possessions matched to the pipeline (229) whose label is
      one of the 4 tactics; annA = row_order <= 150. Reports macro-F1, F1 isolation, CIs by game and the
      paired bootstrap M4 - M3. Git state is recorded before --out exists; --out must be gitignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from smartcoach.config import load_config  # noqa: E402
from smartcoach.evaluation import manual_eval as me  # noqa: E402
from smartcoach.labeling.stage2 import HALF_SPLIT, sha256_file  # noqa: E402
from smartcoach.training import weak_baselines as wb  # noqa: E402

import evaluate_stage2_single as ev  # noqa: E402

FLAG = "annotation=split_with_cross_review · TẠM THỜI · độ nhạy làm sạch nhãn (v2), v1 vẫn là kết quả chính"
VALID = set(me.TACTICS4) | {"unclear"}
SOURCES = ("human", "ai_suggested", "unknown")
NON_HUMAN_FLAG = "source != human: KHÔNG phải nhãn người gán lại; chỉ là độ nhạy, không thay nhãn chính"
ANN = ROOT / "data/annotations"
KEY = ANN / "review_v2_key/review_v2_key.csv"
V1 = ANN / "stage2_labels_v1.parquet"
V2 = ANN / "stage2_labels_v2.parquet"
CHANGES = ANN / "labels_v2_changes.csv"


def check_sheet(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Validated (review_id, label, notes); raises with every problem listed."""
    problems = []
    if list(sheet.columns[:4]) != ["id", "duration_s", "label", "notes"]:
        problems.append(f"columns changed: {list(sheet.columns)}")
    ids, kids = set(sheet["id"]), set(key["review_id"])
    if ids != kids or len(sheet) != len(key):
        problems.append(f"ids differ from the key: missing {sorted(kids - ids)}, extra {sorted(ids - kids)}")
    lab = sheet["label"].fillna("").astype(str).str.strip().str.lower()
    no_traj = set(key.loc[key["T"] == 0, "review_id"])
    for i, l in zip(sheet["id"], lab):
        if l == "" and i not in no_traj:
            problems.append(f"{i}: empty label")
        elif l != "" and l not in VALID:
            problems.append(f"{i}: invalid label {l!r}")
    if problems:
        raise SystemExit("NOT BUILT:\n  " + "\n  ".join(problems))
    return pd.DataFrame({"review_id": sheet["id"], "label": lab, "notes": sheet["notes"].fillna("")})


def cmd_build(args) -> int:
    if V2.exists() or CHANGES.exists():
        print(f"NOT BUILT: {V2} or {CHANGES} exists")
        return 2
    key = pd.read_csv(KEY, dtype={"possession_id": str})
    filled = check_sheet(pd.read_csv(args.filled, dtype=str, encoding="utf-8"), key)
    v1 = pd.read_parquet(V1)
    v2 = v1.copy()
    rel = filled.merge(key[["review_id", "possession_id", "row_order", "half", "matched"]], on="review_id")
    idx = v2.set_index("possession_id").index
    v2["review_v2_source"] = pd.Series([None] * len(v2), dtype=object)
    log = []
    for r in rel.itertuples():
        pos = idx.get_loc(r.possession_id)
        old = v2.iat[pos, v2.columns.get_loc("final_label")]
        missing = r.label == ""
        if not missing:
            v2.iat[pos, v2.columns.get_loc("final_label")] = r.label
            v2.iat[pos, v2.columns.get_loc("review_v2_source")] = args.source
        log.append({"possession_id": r.possession_id, "review_id": r.review_id, "row_order": r.row_order,
                    "half": r.half, "matched_to_pipeline": bool(r.matched), "label_v1": old,
                    "label_v2": "" if missing else r.label, "status": "missing" if missing else "labeled",
                    "changed": (not missing) and old != r.label, "source": args.source, "notes_v2": r.notes})
    log = pd.DataFrame(log).sort_values("row_order")
    v2.to_parquet(V2, index=False)
    log.to_csv(CHANGES, index=False, encoding="utf-8")
    lab = log[log["status"] == "labeled"]
    summary = {"flag": FLAG, "source": args.source,
               "source_flag": None if args.source == "human" else NON_HUMAN_FLAG,
               "filled_sha256": sha256_file(args.filled), "v1_sha256": sha256_file(V1),
               "v2_sha256": sha256_file(V2), "changes_sha256": sha256_file(CHANGES),
               "n_rows": int(len(log)), "n_missing": int((log["status"] == "missing").sum()),
               "n_relabeled": int(len(lab)), "n_changed": int(log["changed"].sum()),
               "n_changed_matched": int((log["changed"] & log["matched_to_pipeline"]).sum()),
               "transitions": lab.groupby(["half", "label_v1", "label_v2"]).size().rename("n").reset_index().to_dict("records")}
    (ANN / "labels_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def subsets(base: pd.DataFrame, labels: pd.Series):
    tac = labels.isin(me.TACTICS4).to_numpy()
    first = (base["row_order"] <= HALF_SPLIT).to_numpy()
    return {"E-main": tac, "E-annA": tac & first, "E-annB": tac & ~first}


def cmd_score(args) -> int:
    out = Path(args.out)
    snap = wb.prepare_output_dir(out)
    cfg = load_config(ROOT / "configs/eval_manual_35b.yaml")
    b = cfg["bootstrap"]
    _, frames = ev.load_frozen(cfg)
    if len(frames) != 23:
        raise SystemExit(f"expected 23 locked files, got {len(frames)}")
    base = next(iter(frames.values()))[["pipe_id", "stage1_id", "game_id"]]
    games = base["game_id"].to_numpy()
    pid = base["pipe_id"].to_numpy()
    preds = {k: df.set_index("pipe_id").reindex(pid)["pred"].to_numpy(dtype=object) for k, df in frames.items()}
    versions = {}
    for name, path in (("v1", V1), ("v2", V2)):
        lab = pd.read_parquet(path)[["possession_id", "final_label", "row_order"]]
        merged = base.merge(lab, left_on="stage1_id", right_on="possession_id", how="left")
        versions[name] = (merged, merged["final_label"])
    if sha256_file(V1) != cfg["labels_sha256"]:
        raise SystemExit("v1 labels sha256 differs from the config")
    rows, paired = [], []
    for ver, (merged, labels) in versions.items():
        masks = subsets(merged, labels)
        true = labels.to_numpy(dtype=object)
        if ver == "v1":
            assert masks["E-main"].sum() == 217, masks["E-main"].sum()
        for (model, seed), pr in preds.items():
            for sub, m in masks.items():
                r = me.evaluate_predictions(true[m], pr[m], games[m], "4class", b["n"], b["seed"], b["level"])
                rows.append({"version": ver, "subset": f"{sub}-{ver}", "model": model, "seed": seed,
                             **{k: r.get(k) for k in ("n", "n_games", "macro_f1", "accuracy", "f1_isolation",
                                                       "support_isolation", "macro_f1_ci_game_lo", "macro_f1_ci_game_hi",
                                                       "n_pred_outside")}})
        for sub, m in masks.items():
            a = [preds[k][m] for k in sorted(k for k in preds if k[0] == "M4_xgboost_all21")]
            res = me.paired_bootstrap_macro_f1(true[m], a, [preds[("M3_weak_rule", None)][m]], games[m],
                                               b["n"], b["seed"], b["level"])
            paired.append({"version": ver, "subset": f"{sub}-{ver}", "comparison": "M4 - M3", **res})
    per = pd.DataFrame(rows)
    summ = per.groupby(["version", "subset", "model"], sort=False).agg(
        n=("n", "first"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        f1_isolation_mean=("f1_isolation", "mean"), support_isolation=("support_isolation", "first")).reset_index()
    paired = pd.DataFrame(paired)
    v1_m4 = summ[(summ.subset == "E-main-v1") & (summ.model == "M4_xgboost_all21")]["macro_f1_mean"].iloc[0]
    locked = pd.read_csv(ROOT / "outputs/3.5b/metrics/summary.csv")
    ref = locked[(locked.subset == "E-main") & (locked.model == "M4_xgboost_all21")]["macro_f1_mean"].iloc[0]
    assert abs(v1_m4 - ref) < 1e-12, (v1_m4, ref)          # v1 reproduces the locked 3.5b number
    per.to_csv(out / "per_seed.csv", index=False, encoding="utf-8")
    summ.to_csv(out / "summary.csv", index=False, encoding="utf-8")
    paired.to_csv(out / "paired.csv", index=False, encoding="utf-8")
    info = {"flag": FLAG, "git": snap, "v1_sha256": sha256_file(V1), "v2_sha256": sha256_file(V2),
            "preds_manifest_sha256": sha256_file(ROOT / cfg["preds_dir"] / ev.MANIFEST), "bootstrap": b,
            "v1_reproduces_locked_M4_Emain": True}
    (out / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{FLAG}]")
    show = summ[summ.model.isin(["M3_weak_rule", "M4_xgboost_all21"])]
    print(show.to_string(index=False))
    print(paired[["subset", "diff", "ci_lo", "ci_hi", "n"]].to_string(index=False))
    print(f"-> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    bld = sub.add_parser("build")
    bld.add_argument("--filled", required=True)
    bld.add_argument("--source", required=True, choices=SOURCES)
    sc = sub.add_parser("score")
    sc.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return cmd_build(args) if args.cmd == "build" else cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
