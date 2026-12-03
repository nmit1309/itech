"""
3d-1 section 2 (exploratory): out-of-fold M4 tactic predictions and the selection check.

Plan: configs/3d_prereg.yaml analysis_3d1 (v1.3, commit c3ba5ce, before any PPP or tactic_oof).
WEAK-LABEL MODEL: M4 = xgboost all21 C5 fitted on the 3.4c weak labels; no hand label is read.

Usage (venv active, from smartcoach-model/, clean tree):
  python scripts/crossfit_3d1.py --out outputs/3d/crossfit_run1
Writes outputs/3d/tactic_oof.parquet (refuses to overwrite) and the selection-check tables in --out.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data.dataset import compute_class_weights
from smartcoach.evaluation import tactic_ppp as tp
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
OOF = ROOT / "outputs" / "3d" / "tactic_oof.parquet"


def _load_wb_script():
    spec = importlib.util.spec_from_file_location("run_weak_baselines", ROOT / "scripts" / "run_weak_baselines.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def crossfit(d, c, model_cfgs, seeds, log):
    class_names = c["modes"]["C5"]
    sets = wb.feature_sets(d["feature_names"], c["circular14"])
    col = {n: i for i, n in enumerate(d["feature_names"])}
    X = d["X"][:, [col[n] for n in sets["all21"]]]
    y_all = wb.encode_labels(d["labels"], class_names)
    order = np.argsort(d["ids"])               # rows sorted by possession_id for GroupKFold
    folds = tp.game_folds(d["games"][order])
    fold_of_row = np.array([folds[g] for g in d["games"]])
    excluded = set().union(*d["excluded"].values())
    if len(excluded) != 602:
        raise SystemExit(f"expected 602 excluded ids, got {len(excluded)}")
    proba = np.zeros((len(d["ids"]), len(class_names)))
    fold_log = []
    for k in range(tp.N_FOLDS):
        idx = tp.fold_indices(fold_of_row, k, d["keep"], y_all >= 0)
        tp.check_fold(idx, d["ids"], d["games"], excluded)
        ytr, yva = y_all[idx["train"]], y_all[idx["val"]]
        for seed in seeds:
            np.random.seed(seed)
            t0 = time.perf_counter()
            model = wb.build_tabular("xgboost", len(class_names), seed, model_cfgs)
            w = compute_class_weights(ytr.tolist(), len(class_names)).numpy()[ytr]
            model.fit(X[idx["train"]], ytr, w, X_val=X[idx["val"]], y_val=yva, X_val_shuffled=X[idx["val"]])
            proba[idx["predict"]] += model.predict_proba(X[idx["predict"]]) / len(seeds)
            row = {"fold": k, "seed": seed, "n_train": len(idx["train"]), "n_val": len(idx["val"]),
                   "n_predict": len(idx["predict"]), "games_predict": len(set(d["games"][idx["predict"]])),
                   "best_round": model.best_epoch, "seconds": round(time.perf_counter() - t0, 2)}
            fold_log.append(row)
            log(json.dumps(row))
    tactic, conf, p4 = tp.forced_tactic(proba, class_names)
    oof = pd.DataFrame({"possession_id": d["ids"], "game_id": d["games"], "fold": fold_of_row,
                        "excluded_from_fit": [i in excluded for i in d["ids"]], "weak_label": d["labels"],
                        "tactic": tactic, "confidence": conf})
    for j, name in enumerate(class_names):
        oof[f"p5_{name}"] = proba[:, j]
    for j, name in enumerate(tp.TACTICS):
        oof[f"p4_{name}"] = p4[:, j]
    return oof, pd.DataFrame(fold_log)


def share_table(df, group_col, value_col, levels):
    rows = []
    for g, sub in df.groupby(group_col):
        counts = sub[value_col].value_counts()
        rows.append({group_col: g, "n": len(sub), **{f"{lev}_n": int(counts.get(lev, 0)) for lev in levels},
                     **{f"{lev}_pct": 100 * counts.get(lev, 0) / len(sub) for lev in levels}})
    return pd.DataFrame(rows)


def selection_check(oof, runs, gap_pp, out, log):
    usable = runs[runs["drop_reason"].isna()].copy()
    m = usable.merge(oof[["possession_id", "tactic", "confidence"]], on="possession_id", how="left", validate="1:1")
    if m["tactic"].isna().any() or len(m) != 12089:
        raise SystemExit("OOF does not cover the 12089 usable runs")
    m["group"] = np.where(m["efficiency_eligible"].astype(bool), "kept", "dropped")
    m["drop_kind"] = np.where(m["group"] == "kept", "kept",
                              np.where(m["match"] != "ending", m["match"], "offense_unknown"))
    tac = share_table(m, "group", "tactic", tp.TACTICS)
    tac_kind = share_table(m, "drop_kind", "tactic", tp.TACTICS)
    m["time_cell"] = np.where(m["quarter"] >= 4, "q4_ot", "q1_3")
    time_tab = share_table(m, "group", "time_cell", ["q1_3", "q4_ot"])
    st_levels = sorted(m["start_type"].fillna("undefined").unique())
    m["start_type_f"] = m["start_type"].fillna("undefined")
    start_tab = share_table(m, "group", "start_type_f", st_levels)
    num = (m.groupby("group")[["time_left_period_s", "control_confidence", "duration_s", "T", "score_margin_start",
                                "confidence"]]
           .describe(percentiles=[0.25, 0.5, 0.75]).T.reset_index())
    num.columns = ["variable", "stat"] + list(num.columns[2:])
    kept = tac.set_index("group").loc["kept"]
    dropped = tac.set_index("group").loc["dropped"]
    gaps = {t: float(kept[f"{t}_pct"] - dropped[f"{t}_pct"]) for t in tp.TACTICS}
    material = {t: abs(v) > gap_pp for t, v in gaps.items()}
    stop = material["fast_break"] or material["isolation"]
    for name, t in [("selection_tactic_share.csv", tac), ("selection_tactic_by_drop_kind.csv", tac_kind),
                    ("selection_time_cell.csv", time_tab), ("selection_start_type.csv", start_tab),
                    ("selection_numeric.csv", num)]:
        t.to_csv(out / name, index=False, encoding="utf-8")
    result = {"gap_pp_kept_minus_dropped": gaps, "threshold_pp": gap_pp, "material": material,
              "stop_section3": bool(stop), "n_kept": int((m["group"] == "kept").sum()),
              "n_dropped": int((m["group"] == "dropped").sum())}
    (out / "selection_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(tac.to_string())
    log(json.dumps(result, indent=2))
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--oof-path", default=str(OOF),
                    help="where to write the OOF predictions (reproduce.sh: inside --out, never the locked file)")
    args = ap.parse_args()
    prereg = load_config(ROOT / "configs" / "3d_prereg.yaml")["analysis_3d1"]
    out = ROOT / args.out
    oof_path = Path(args.oof_path) if Path(args.oof_path).is_absolute() else ROOT / args.oof_path
    if oof_path.exists():
        raise SystemExit(f"{oof_path} exists; the OOF predictions are produced once.")
    commit = wb.prepare_output_dir(out, require_clean=True)
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    log(f"git: {commit}")
    c = load_config(ROOT / "configs" / "weak_baseline.yaml")
    d = _load_wb_script().load_data(c, need_trajectories=False)
    model_cfgs = {"xgboost": load_config(ROOT / "configs" / "model_xgboost.yaml")}
    seeds = prereg["tactic_oof"]["seeds"]
    t0 = time.perf_counter()
    oof, fold_log = crossfit(d, c, model_cfgs, seeds, log)
    log(f"crossfit {time.perf_counter() - t0:.1f} s")
    oof.to_parquet(oof_path, index=False)
    fold_log.to_csv(out / "fold_log.csv", index=False, encoding="utf-8")
    runs = pd.read_csv(ROOT / prereg["source_join"], dtype={"game_id": str})
    res = selection_check(oof, runs, prereg["selection_check"]["material_gap_pp"], out, log)
    (out / "run_info.json").write_text(json.dumps({"git": commit, "oof": str(oof_path.relative_to(ROOT)), "seeds": seeds,
                                                   "selection": res}, indent=2), encoding="utf-8")
    (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("STOP: material gap in fast_break or isolation -> no section 3" if res["stop_section3"]
        else "selection check passed -> section 3 may run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
