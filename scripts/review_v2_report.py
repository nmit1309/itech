"""
review_v2 aggregates for the report (v1.1): no possession id, no review id leaves data/annotations/.

  python scripts/review_v2_report.py --run outputs/3.5b_v2/<run> --out reports/review_v2

Reads data/annotations/labels_v2_changes.csv + labels_v2_summary.json (written by labels_v2.py build) and the
scored run (summary.csv, paired.csv, info.json, SENSITIVITY.txt). Writes:
  transitions.csv     v1 label x v2 label counts (v2 "missing" = blank in the returned sheet), per subset
  notes_groups.csv    notes coded into groups (rules below), per subset, with the "not an organized possession" share
  metrics/summary.csv, metrics/paired.csv, metrics/info.json   copied from the run (aggregates only)
  summary.json        counts and provenance
and data/annotations/review_v2_notes_coded.csv (gitignored, per review id).

Notes coding (EXPLORATORY, keyword rules written by Claude after reading the 36 notes; first rule that fires):
  label in the 4 tactics                           -> co_chien_thuat
  blank label, "lỗi", "không thấy bóng", "không dựng được"  -> loi_du_lieu
  "ném phạt"                                       -> nem_phat
  "biên", "bóng chết"                              -> nem_bien_bong_chet
  "bật bảng", "tranh bóng", "putback"              -> tranh_bong_bat_bang
  otherwise                                        -> khac_chua_xep
"Not an organized possession" = nem_bien_bong_chet + nem_phat + tranh_bong_bat_bang + loi_du_lieu (lower bound);
upper bound adds khac_chua_xep.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data/annotations"
CHANGES = ANN / "labels_v2_changes.csv"
SUMMARY = ANN / "labels_v2_summary.json"
CODED = ANN / "review_v2_notes_coded.csv"
TACTICS4 = ("pick_and_roll", "isolation", "motion_offense", "fast_break")
LABELS = TACTICS4 + ("unclear",)
GROUPS = ("co_chien_thuat", "nem_bien_bong_chet", "nem_phat", "tranh_bong_bat_bang", "loi_du_lieu", "khac_chua_xep")
NOT_ORGANIZED = ("nem_bien_bong_chet", "nem_phat", "tranh_bong_bat_bang", "loi_du_lieu")
RULES = (
    ("loi_du_lieu", ("lỗi", "không thấy bóng", "không dựng được")),
    ("nem_phat", ("ném phạt",)),
    ("nem_bien_bong_chet", ("biên", "bóng chết")),
    ("tranh_bong_bat_bang", ("bật bảng", "tranh bóng", "putback")),
)
FLAG = "KHÁM PHÁ (mã hóa ghi chú sau khi đọc; luật từ khóa do Claude viết)"


def _norm(s) -> str:
    return unicodedata.normalize("NFC", "" if pd.isna(s) else str(s)).casefold()


def code_note(label: str, notes) -> str:
    lab = _norm(label).strip()
    if lab in TACTICS4:
        return "co_chien_thuat"
    if lab == "":
        return "loi_du_lieu"
    text = _norm(notes)
    for group, words in RULES:
        if any(w in text for w in words):
            return group
    return "khac_chua_xep"


def subsets(log: pd.DataFrame) -> dict:
    final_v2 = log["label_v2"].where(log["status"] == "labeled", log["label_v1"])
    m = log["matched_to_pipeline"].astype(bool)
    return {
        "all": pd.Series(True, index=log.index),
        "labeled": log["status"] == "labeled",
        "matched_to_pipeline": m,
        "not_matched": ~m,
        "e_main_v1": m & log["label_v1"].isin(TACTICS4),
        "e_main_v2": m & final_v2.isin(TACTICS4),
        "half_A": log["half"] == "A",
        "half_B": log["half"] == "B",
    }


def transitions(log: pd.DataFrame, subs: dict) -> pd.DataFrame:
    v2 = log["label_v2"].where(log["status"] == "labeled", "missing")
    rows = []
    for name, mask in subs.items():
        if name == "labeled":
            continue
        tab = pd.crosstab(log.loc[mask, "label_v1"], v2[mask])
        for a in LABELS:
            row = {"subset": name, "label_v1": a}
            for b in LABELS + ("missing",):
                row[b] = int(tab.at[a, b]) if a in tab.index and b in tab.columns else 0
            row["total"] = sum(row[b] for b in LABELS + ("missing",))
            rows.append(row)
    return pd.DataFrame(rows)


def groups_table(log: pd.DataFrame, subs: dict) -> pd.DataFrame:
    rows = []
    for name, mask in subs.items():
        g = log.loc[mask, "notes_group"].value_counts()
        n = int(mask.sum())
        row = {"subset": name, "n": n, **{k: int(g.get(k, 0)) for k in GROUPS}}
        lo = sum(row[k] for k in NOT_ORGANIZED)
        hi = lo + row["khac_chua_xep"]
        row.update({"not_organized_lo": lo, "not_organized_hi": hi,
                    "share_not_organized_lo": lo / n if n else float("nan"),
                    "share_not_organized_hi": hi / n if n else float("nan")})
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    run, out = ROOT / a.run, ROOT / a.out
    log = pd.read_csv(CHANGES, dtype={"label_v2": str, "notes_v2": str}, keep_default_na=False, encoding="utf-8")
    built = json.loads(SUMMARY.read_text(encoding="utf-8"))
    log["notes_group"] = [code_note(l, n) for l, n in zip(log["label_v2"], log["notes_v2"])]
    log[["review_id", "half", "matched_to_pipeline", "label_v1", "label_v2", "status", "source", "notes_v2",
         "notes_group"]].to_csv(CODED, index=False, encoding="utf-8")
    subs = subsets(log)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    tr = transitions(log, subs)
    gt = groups_table(log, subs)
    tr.to_csv(out / "transitions.csv", index=False, encoding="utf-8")
    gt.to_csv(out / "notes_groups.csv", index=False, encoding="utf-8")
    for f in ("summary.csv", "paired.csv", "info.json"):
        shutil.copyfile(run / f, out / "metrics" / f)
    lab = log["status"] == "labeled"
    summ = {
        "flag_notes": FLAG, "source": built["source"], "source_flag": built.get("source_flag"),
        "sensitivity_txt": (run / "SENSITIVITY.txt").read_text(encoding="utf-8").strip(),
        "filled_sha256": built["filled_sha256"], "v1_sha256": built["v1_sha256"], "v2_sha256": built["v2_sha256"],
        "run": a.run, "run_git": json.loads((run / "info.json").read_text(encoding="utf-8"))["git"],
        "n": int(len(log)), "n_labeled": int(lab.sum()), "n_missing": int((~lab).sum()),
        "n_unclear_v2": int((log["label_v2"] == "unclear").sum()),
        "n_tactic_v2": int(log["label_v2"].isin(TACTICS4).sum()),
        "n_changed": int(log["changed"].astype(str).eq("True").sum()),
        "n_same": int((lab & log["label_v1"].eq(log["label_v2"])).sum()),
        "subset_n": {k: int(v.sum()) for k, v in subs.items()},
        "n_changed_matched": int((log["changed"].astype(str).eq("True") & subs["matched_to_pipeline"]).sum()),
        "n_changed_e_main_v1": int((log["changed"].astype(str).eq("True") & subs["e_main_v1"]).sum()),
        "e_main_v1_left": int((subs["e_main_v1"] & ~subs["e_main_v2"]).sum()),
        "e_main_v2_entered": int((~subs["e_main_v1"] & subs["e_main_v2"]).sum()),
    }
    (out / "summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{FLAG}]")
    print(json.dumps(summ, indent=2, ensure_ascii=False))
    print(tr[tr.subset.isin(["all", "matched_to_pipeline"])].to_string(index=False))
    print(gt.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
