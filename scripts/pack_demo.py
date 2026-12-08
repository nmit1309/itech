"""Đóng gói demo: outputs/dashboard_bundle/ + outputs/llm/cache/ -> outputs/demo_pack_<commit>.zip (tất định),
kèm demo_manifest.json (sha256 từng file, commit, prompt_sha256, model, digest). Logic: src/smartcoach/demo_pack.py.

GÓI CHỨA NHÃN NGƯỜI: không chia sẻ công khai, không commit (outputs/ nằm trong .gitignore).

Chạy: python scripts/pack_demo.py [--allow-dirty]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach import demo_pack as dp  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true", help="cho phép đóng gói khi cây làm việc chưa commit")
    a = ap.parse_args(argv)
    try:
        out = dp.pack(allow_dirty=a.allow_dirty)
    except dp.PackError as e:
        print(f"dừng: {e}")
        return 2
    print(f"ghi {out.relative_to(ROOT)} ({out.stat().st_size} byte), sha256 {dp.sha256_bytes(out.read_bytes())}")
    print("Gói chứa nhãn người: chỉ chép tay giữa máy của nhóm, không chia sẻ công khai.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
