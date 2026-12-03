"""
Phase 3.5b-0, parts A2-A4, A6, A7: audit the imported Stage 2 hand labels. No model is loaded or run.

Reads data/annotations/stage2_labels_v1.parquet (from import_annotations.py --stage2), the 3.4d match table,
the fit_ids.json of every pre-registered run (configs/eval_manual.yaml) and the game split of configs/data.yaml.
Per-possession outputs go to data/annotations/audit_v1/ (gitignored, they carry labels and notes);
aggregate tables go to reports/3.5b-0/ and the proposed evaluation sets to configs/eval_sets_3.5b.yaml.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from smartcoach.config import load_config
from smartcoach.labeling.stage2 import (
    NOTE_TAGS_V1 as NOTE_TAGS, STAGE2_LABELS, UNCLEAR, adjusted_half_effect, agreement_by, confusion_suggested_final,
    fisher_2x2, half_of, has_note, sha256_file, sha256_ids, stratified_permutation, tag_table,
)
from smartcoach.schema import TACTIC_CLASSES
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261202


def md(frame: pd.DataFrame) -> str:
    """Markdown table without the tabulate dependency."""
    f = frame.copy()
    f.index = f.index.map(str)
    head = [str(f.index.name or "")] + [str(c) for c in f.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for idx, row in f.iterrows():
        cells = [idx] + [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def registered_runs(eval_cfg: dict) -> dict:
    runs = {}
    for m in eval_cfg["models"]:
        if m["kind"] == "weak_rule":
            continue
        for seed in eval_cfg["seeds"]:
            runs[f"{m['name']}_s{seed}"] = ROOT / m["run_dir"].format(seed=seed)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default=str(ROOT / "data/annotations/stage2_labels_v1.parquet"))
    ap.add_argument("--raw", default=str(ROOT / "data/annotations/raw/labeling_sheet_clean_v2-1.csv"))
    ap.add_argument("--private-out", default=str(ROOT / "data/annotations/audit_v1"))
    ap.add_argument("--report-out", default=str(ROOT / "reports/3.5b-0"))
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--eval-sets-out", default=str(ROOT / "configs/eval_sets_3.5b.yaml"))
    args = ap.parse_args()
    priv, rep = Path(args.private_out), Path(args.report_out)
    priv.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    tables: dict = {}

    labels = pd.read_parquet(args.labels)
    labels["half"] = half_of(labels["row_order"])

    # ------------------------------------------------------------ A2 matching (3.4d function, unchanged)
    wcfg = load_config(ROOT / "configs/weak_baseline.yaml")["annotated_sources"]
    matches_path = ROOT / wcfg["stage2_matches"]
    merged = wb.match_stage2_sheet(args.raw, matches_path, wcfg["min_iou"])
    merged = merged.set_index("possession_id").loc[labels["possession_id"]].reset_index()
    labels["matched"] = merged["matched"].to_numpy()
    labels["pipe_id"] = np.where(labels["matched"], merged["pipe_id"], None)
    labels["iou"] = merged["iou"].to_numpy()
    dead = pd.read_csv(matches_path, usecols=["s1_id", "s1_dead_share"], dtype={"s1_id": str}).set_index("s1_id")
    labels["s1_dead_share"] = labels["possession_id"].map(dead["s1_dead_share"]).to_numpy()
    pipe_games = set(pd.read_csv(matches_path, usecols=["game_id"], dtype=str)["game_id"])

    def reason(r):
        if r.matched:
            return "matched"
        if r.game_id not in pipe_games:
            return "game_not_in_pipeline_comparison"
        if pd.isna(r.iou) or r.iou == 0:
            return "no_overlapping_pipeline_possession"
        return "low_iou_dead_ball_gt50pct" if r.s1_dead_share > 0.5 else "low_iou_other"

    labels["match_reason"] = [reason(r) for r in labels.itertuples()]
    dup_pipe = labels.loc[labels["matched"], "pipe_id"]
    out["A2"] = {
        "matched": int(labels["matched"].sum()), "unmatched": int((~labels["matched"]).sum()),
        "reasons": labels["match_reason"].value_counts().to_dict(),
        "many_to_one_pipe_ids": sorted(dup_pipe[dup_pipe.duplicated()].unique().tolist()),
        "one_to_many": "structurally impossible: pipeline possessions are disjoint in time, so at most one "
                       "can reach IoU > 0.5 with a Stage 1 possession; the 3.4d table keeps one best match per row",
        "previous_3.4d_figure": "205/300 was measured on runs/stage12_rerun/.../labeling_sheet.csv, a different "
                                "300-row sample; overlap with this table is 101 possession ids",
        "iou_matched_median": float(labels.loc[labels["matched"], "iou"].astype(float).median()),
    }
    tables["A2_label_by_match"] = pd.crosstab(labels["final_label"], labels["matched"]).reindex(STAGE2_LABELS)
    tables["A2_label_by_reason"] = pd.crosstab(labels["final_label"], labels["match_reason"]).reindex(STAGE2_LABELS)
    tables["A2_match_by_game"] = pd.crosstab(labels["game_id"], labels["matched"])

    # ------------------------------------------------------------ A3 overlap with model training
    data_cfg = load_config(ROOT / "configs/data.yaml")
    weak = wb.read_weak_labels(ROOT / "data/real/weak_labels.csv")
    split_games = wb.split_games(weak["game_id"].tolist(),
                                 [data_cfg["train_ratio"], data_cfg["val_ratio"], data_cfg["test_ratio"]], data_cfg["seed"])
    game_split = {g: s for s, gs in split_games.items() for g in gs}
    labels["game_split"] = labels["game_id"].map(game_split).fillna("not_in_60_games")
    eval_cfg = load_config(ROOT / "configs/eval_manual.yaml")
    runs = registered_runs(eval_cfg)
    fit_status = {}
    for name, run_dir in runs.items():
        fit = json.loads((run_dir / wb.FIT_IDS_FILE).read_text(encoding="utf-8"))
        train, val = set(fit["train"]), set(fit["val"])
        fit_status[name] = labels["pipe_id"].map(
            lambda p: "train" if p in train else "val" if p in val else ("excluded" if p else "unmatched"))
    status = pd.DataFrame(fit_status)
    same_for_all = bool((status.nunique(axis=1) == 1).all())
    labels["fit_status"] = status.iloc[:, 0]
    excluded_sources = wb.annotated_ids_from_sources(wcfg | {"key_csv": "data/real/annotation/key.csv"}, ROOT)
    labels["in_old_stage2_exclusion"] = labels["pipe_id"].isin(excluded_sources.get("stage2_sheet", set()))
    labels["in_34c_pack"] = labels["pipe_id"].isin(excluded_sources.get("key_csv", set()))
    out["A3"] = {
        "split_seed": data_cfg["seed"], "games_per_split": {s: len(g) for s, g in split_games.items()},
        "registered_runs_checked": sorted(runs), "fit_status_identical_across_runs": same_for_all,
        "matched_by_fit_status": labels.loc[labels["matched"], "fit_status"].value_counts().to_dict(),
        "matched_in_test_split_games": int((labels["matched"] & (labels["game_split"] == "test")).sum()),
        "excluded_because_in_old_stage2_sheet": int(labels["in_old_stage2_exclusion"].sum()),
        "excluded_because_in_34c_pack": int(labels["in_34c_pack"].sum()),
        "exclusion_list_source": wcfg["stage2_sheet"],
        "exclusion_list_sha256": sha256_file(ROOT / wcfg["stage2_sheet"]),
    }
    gs = labels.groupby("game_id").agg(split=("game_split", "first"), rows=("possession_id", "size"),
                                       matched=("matched", "sum"))
    for st in ["train", "val", "excluded"]:
        gs[f"matched_{st}"] = labels.assign(x=labels["fit_status"] == st).groupby("game_id")["x"].sum()
    tables["A3_game_by_split"] = gs
    tables["A3_label_by_fit_status"] = pd.crosstab(labels.loc[labels.matched, "final_label"],
                                                   labels.loc[labels.matched, "fit_status"]).reindex(STAGE2_LABELS)

    # ------------------------------------------------------------ A4 reliability signals
    nonu = labels[labels["final_label"] != UNCLEAR]
    agree_half = agreement_by(labels, "half")
    tables["A4_agree_by_half"] = agree_half
    tables["A4_agree_by_review"] = agreement_by(labels, "needs_manual_review")
    tables["A4_agree_by_half_review"] = agreement_by(labels.assign(hr=labels["half"] + " / review=" +
                                                                   labels["needs_manual_review"].astype(str)), "hr")
    tables["A4_notes_unclear_by_half"] = labels.groupby("half").agg(
        rows=("possession_id", "size"), with_note=("note", lambda s: int(has_note(s).sum())),
        unclear=("final_label", lambda s: int((s == UNCLEAR).sum())))
    tables["A4_confusion_suggested_x_final"] = confusion_suggested_final(labels)
    tables["A4_composition_suggested_by_half"] = pd.crosstab(labels["suggested_tactic"], labels["half"])
    tables["A4_composition_review_by_half"] = pd.crosstab(labels["needs_manual_review"], labels["half"])
    a = agree_half.loc["1-150"]; b = agree_half.loc["151-300"]
    u = tables["A4_notes_unclear_by_half"]
    first_u, second_u = int(u.loc["1-150", "unclear"]), int(u.loc["151-300", "unclear"])
    from scipy import stats as st_
    out["A4"] = {
        "fisher_agreement_halves": fisher_2x2(int(b.agree), int(b.n - b.agree), int(a.agree), int(a.n - a.agree)),
        "fisher_unclear_halves": fisher_2x2(second_u, 150 - second_u, first_u, 150 - first_u),
        "chi2_composition_suggested": float(st_.chi2_contingency(tables["A4_composition_suggested_by_half"])[1]),
        "chi2_composition_review": float(st_.chi2_contingency(tables["A4_composition_review_by_half"])[1]),
        "logistic_agree_adjusted": adjusted_half_effect(labels),
        "perm_agree_stratified": stratified_permutation(
            nonu, (nonu["final_label"] == nonu["suggested_tactic"]).astype(float), args.n_perm, SEED),
        "perm_unclear_stratified": stratified_permutation(
            labels, (labels["final_label"] == UNCLEAR).astype(float), args.n_perm, SEED + 1),
        "note_on_order": "row_order is the order of the raw file; whether it equals labeling order is not recorded",
    }

    # ------------------------------------------------------------ A6 note tags
    tags = tag_table(labels, NOTE_TAGS)   # v1 tagger: reproduces reports/3.5b-0
    tagged = pd.concat([labels, tags], axis=1)
    tables["A6_tag_counts"] = pd.DataFrame({"rows": tags.sum(), "rows_1_150": tags[labels.half == "1-150"].sum()})
    tables["A6_tag_by_final_label"] = pd.DataFrame(
        {lab: tags[labels["final_label"] == lab].sum() for lab in STAGE2_LABELS})
    noted = tagged[has_note(tagged["note"])]
    sample = noted.sample(15, random_state=SEED)
    tables["A6_check_sample"] = pd.DataFrame({
        "possession_id": sample["possession_id"], "final_label": sample["final_label"],
        "tags": [", ".join(t for t in NOTE_TAGS if r[t]) or "(none)" for _, r in sample.iterrows()],
        "note": sample["note"].str.replace("|", "/", regex=False).str.replace("\n", " ", regex=False),
    }).set_index("possession_id")
    raw = pd.read_csv(args.raw, dtype=str, keep_default_na=False, encoding="utf-8").set_index("possession_id")
    ns_old = pd.to_numeric(raw.loc[labels["possession_id"], "n_screens"]).to_numpy() > 0
    ns_new = pd.to_numeric(raw.loc[labels["possession_id"], "n_screens_new"]).to_numpy() > 0
    differ = (raw.loc[labels["possession_id"], "n_screens"].astype(float).to_numpy()
              != raw.loc[labels["possession_id"], "n_screens_new"].astype(float).to_numpy())
    pr = np.where(labels["final_label"] == "pick_and_roll", "pick_and_roll", "other_3_classes")
    keep = (labels["final_label"] != UNCLEAR).to_numpy()
    tables["A6_screens_old_vs_PnR"] = pd.crosstab(pd.Series(ns_old[keep], name="n_screens>0"), pd.Series(pr[keep], name="hand"))
    tables["A6_screens_new_vs_PnR"] = pd.crosstab(pd.Series(ns_new[keep], name="n_screens_new>0"), pd.Series(pr[keep], name="hand"))
    out["A6"] = {"rows_with_note": int(len(noted)), "rows_with_any_tag": int(tags.any(axis=1).sum()),
                 "n_screens_differs_from_new": int(differ.sum()), "patterns": NOTE_TAGS}

    # ------------------------------------------------------------ A7 proposed evaluation sets
    base = labels["matched"] & (labels["final_label"] != UNCLEAR)
    sets = {
        "E-unseen": base & (labels["fit_status"] == "excluded"),
        "E-not-train": base & labels["fit_status"].isin(["excluded", "val"]),
        "E-all-matched": base,
        "E-careful": base & (labels["half"] == "1-150"),
        "E-fast": base & (labels["half"] == "151-300"),
    }
    descr = {
        "E-unseen": "matched, not unclear, in no registered model's train or val (only set the pre-registered "
                    "evaluator accepts; candidate E-main)",
        "E-not-train": "matched, not unclear, not in train (val allowed: used for early stopping / boosting rounds)",
        "E-all-matched": "matched, not unclear, any fit status",
        "E-careful": "E-all-matched and rows 1-150",
        "E-fast": "E-all-matched and rows 151-300",
    }
    eval_sets = {"status": "PROPOSED, not applied; waiting for 'DUYỆT 3.5b-0'",
                 "labels_file": "data/annotations/stage2_labels_v1.parquet",
                 "labels_sha256": sha256_file(args.labels),
                 "id_hash": "sha256 of sorted ids joined by newline",
                 "sets": {}}
    rows = []
    for name, mask in sets.items():
        s = labels[mask]
        eval_sets["sets"][name] = {
            "description": descr[name], "n": int(mask.sum()),
            "class_counts": s["final_label"].value_counts().reindex(TACTIC_CLASSES, fill_value=0).to_dict(),
            "n_games": int(s["game_id"].nunique()),
            "stage1_ids_sha256": sha256_ids(s["possession_id"]), "pipe_ids_sha256": sha256_ids(s["pipe_id"]),
            "pipe_ids": sorted(s["pipe_id"].tolist()),
        }
        rows.append({"set": name, "n": int(mask.sum()), "games": int(s["game_id"].nunique()),
                     **s["final_label"].value_counts().reindex(TACTIC_CLASSES, fill_value=0).to_dict()})
    tables["A7_sets"] = pd.DataFrame(rows).set_index("set")
    with open(args.eval_sets_out, "w", encoding="utf-8") as f:
        f.write("# Phase 3.5b-0: PROPOSED evaluation sets (written by scripts/audit_stage2_labels.py). Not applied.\n")
        yaml.safe_dump(eval_sets, f, allow_unicode=True, sort_keys=False)

    # ------------------------------------------------------------ write
    keep_cols = ["possession_id", "game_id", "row_order", "half", "final_label", "suggested_tactic",
                 "needs_manual_review", "matched", "pipe_id", "iou", "match_reason", "game_split", "fit_status",
                 "in_old_stage2_exclusion", "in_34c_pack", *NOTE_TAGS]
    tagged[keep_cols].to_parquet(priv / "stage2_audit_v1.parquet", index=False)
    (rep / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with open(rep / "tables.md", "w", encoding="utf-8") as f:
        f.write("# 3.5b-0 tables (generated by scripts/audit_stage2_labels.py)\n\n")
        for name, t in tables.items():
            f.write(f"## {name}\n\n{md(t)}\n\n")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    for name, t in tables.items():
        print(f"\n## {name}\n{md(t)}")


if __name__ == "__main__":
    main()
