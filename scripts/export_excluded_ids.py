"""
Export the 602 pipeline possession ids that were sent out for hand labeling (3.4c pack, the 3.4d Stage 2 table,
the labeled Stage 2 table, mapped through the 3.4d matching at IoU >= min_iou) to an id-only file:

  data/splits/excluded_ids_602.csv      one column, possession_id, sorted
  data/splits/excluded_ids_602.sha256   sha256 of the csv (also in configs/weak_baseline.yaml annotated_sources)

Built from the raw sources with weak_baselines.annotated_ids_from_sources (id columns only, never a label), so the
training code can then read the id-only file and the hand-labeled sheet need not be packaged.

  python scripts/export_excluded_ids.py           # writes both files (refuses to overwrite a different list)
  python scripts/export_excluded_ids.py --check   # recomputes from the raw sources and compares (exit 1 if not identical)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from smartcoach.config import load_config
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "splits" / "excluded_ids_602.csv"
N_EXPECTED = 602


def from_sources() -> list[str]:
    sources = load_config(ROOT / "configs" / "weak_baseline.yaml")["annotated_sources"]
    missing = [f for f in wb.annotated_raw_source_files(sources) if not (ROOT / f).exists()]
    if missing:
        raise SystemExit(f"raw exclusion sources missing: {missing}")
    ids = sorted(set().union(*wb.annotated_ids_from_sources(sources, ROOT).values()))
    if len(ids) != N_EXPECTED:
        raise SystemExit(f"expected {N_EXPECTED} ids, got {len(ids)}")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    ids = from_sources()
    text = "possession_id\n" + "".join(f"{i}\n" for i in ids)
    if args.check or OUT.exists():
        same = OUT.exists() and OUT.read_bytes() == text.encode("utf-8")
        print(f"{OUT.relative_to(ROOT).as_posix()}: {'identical' if same else 'DIFFERENT'} "
              f"to the list rebuilt from the raw sources ({len(ids)} ids)")
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(text.encode("utf-8"))
    digest = wb.file_sha256(OUT)
    OUT.with_suffix(".sha256").write_text(f"{digest}  {OUT.name}\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({len(ids)} ids), sha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
