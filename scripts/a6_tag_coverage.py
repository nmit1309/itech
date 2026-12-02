"""
Phase 3.5b B0, A6 follow-up: coverage of the v2 note tagger. Descriptive statistics, no model, no selection.

Counts per tag with v1 (3.5b-0) and v2 over every note, then samples 15 notes that were NOT in the
3.5b-0 check sample (ids read from reports/3.5b-0/tables.md) with a new seed, for a manual coverage check.

Usage: python scripts/a6_tag_coverage.py [--seed 20261203] [--out reports/3.5b-B0/a6_coverage.md]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from smartcoach.labeling.stage2 import NOTE_TAGS, NOTE_TAGS_V1, has_note, tag_table

ROOT = Path(__file__).resolve().parents[1]


def previous_sample_ids(tables_md: Path) -> list[str]:
    text = tables_md.read_text(encoding="utf-8")
    section = text.split("## A6_check_sample", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"^\| (\d{10}_\d{4}) \|", section, flags=re.M)


def tags_str(row: pd.Series, names) -> str:
    return ", ".join(t for t in names if row[t]) or "(none)"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "data/annotations/stage2_labels_v1.parquet"))
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", default=str(ROOT / "reports/3.5b-B0/a6_coverage.md"))
    args = ap.parse_args()

    labels = pd.read_parquet(args.labels)
    noted = labels[has_note(labels["note"])].copy()
    v1, v2 = tag_table(noted, NOTE_TAGS_V1), tag_table(noted, NOTE_TAGS)
    prev = previous_sample_ids(ROOT / "reports/3.5b-0/tables.md")
    if len(prev) != 15:
        raise SystemExit(f"expected 15 ids in the 3.5b-0 check sample, found {len(prev)}")
    pool = noted[~noted["possession_id"].isin(prev)]
    sample = pool.sample(15, random_state=args.seed)

    lines = ["# A6: độ phủ bộ gắn thẻ ghi chú v2 (thống kê mô tả)", "",
             f"Sinh bởi `scripts/a6_tag_coverage.py --seed {args.seed}`. Ghi chú có nội dung: {len(noted)}.", "",
             "| Thẻ | v1 | v2 |", "|---|---|---|"]
    for t in NOTE_TAGS:
        lines.append(f"| {t} | {int(v1[t].sum()) if t in v1 else '—'} | {int(v2[t].sum())} |")
    lines.append(f"| **ít nhất một thẻ** | {int(v1.any(axis=1).sum())} | {int(v2.any(axis=1).sum())} |")
    lines += ["", f"## 15 ghi chú mới (không thuộc mẫu 3.5b-0, seed {args.seed})", "",
              "| possession_id | final_label | thẻ v2 | ghi chú |", "|---|---|---|---|"]
    for idx, r in sample.iterrows():
        note = str(r["note"]).replace("|", "/").replace("\n", " ")
        lines.append(f"| {r['possession_id']} | {r['final_label']} | {tags_str(v2.loc[idx], NOTE_TAGS)} | {note} |")
    lines += ["", f"Có thẻ: {int(v2.loc[sample.index].any(axis=1).sum())}/15.", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
