"""Xuất gói chấm câu giải thích (4B, mục 5): outputs/llm_eval/rating_A.csv, rating_B.csv và khóa
outputs/llm_eval/private/key.csv, theo configs/llm_eval_prereg.yaml. Chỉ đọc cache demo (cache_only), không gọi LLM.

Chạy: python scripts/export_llm_eval_pack.py [--overwrite]
Phát cho người chấm: rating_A.csv cho A, rating_B.csv cho B, kèm docs/llm_eval_rubric.md. KHÔNG phát key.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.dashboard.view import load_bundle  # noqa: E402
from smartcoach.llm.config import load_config  # noqa: E402
from smartcoach.llm.eval_pack import PackError, build_items, load_prereg, write_packs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="ghi đè gói cũ (chỉ khi chưa phát cho người chấm)")
    a = ap.parse_args(argv)
    cfg = load_config()
    if not cfg.cache_only:
        print("dừng: configs/llm.yaml có cache_only: false; gói chấm chỉ đọc cache")
        return 2
    prereg = load_prereg(ROOT)
    try:
        items = build_items(load_bundle(), cfg, prereg)
        paths = write_packs(items, prereg, ROOT, overwrite=a.overwrite)
    except PackError as e:
        print("dừng:", e)
        return 2
    n_tpl = sum(it["source"] != "LLM" for it in items)
    print(f"{len(items)} mục ({len(items) - n_tpl} câu AI, {n_tpl} câu mẫu; nguồn chỉ ghi trong khóa)")
    for k, p in paths.items():
        print(f"{k}: {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
