"""Giải nén gói demo vào đúng chỗ trong repo (outputs/dashboard_bundle/, outputs/llm/cache/).

Kiểm trước khi ghi: sha256 từng file theo demo_manifest.json; chỉ file dưới hai thư mục trên; prompt_sha256,
provider, model, model_digest của gói khớp configs/llm.yaml và prompt trong code của bản clone. Lệch thì dừng
(mã 2), không ghi gì. Logic: src/smartcoach/demo_pack.py.

Chạy: python scripts/unpack_demo.py <đường dẫn zip> [--overwrite] [--check-only]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach import envcheck  # noqa: E402  (thư viện chuẩn; chạy trước mọi gói ngoài, D50)

if __name__ == "__main__" and envcheck.check():
    sys.exit(2)

from smartcoach import demo_pack as dp  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--overwrite", action="store_true", help="thay dữ liệu đã có ở hai thư mục đích")
    ap.add_argument("--check-only", action="store_true", help="chỉ kiểm, không ghi")
    a = ap.parse_args(argv)
    try:
        man = dp.verify(Path(a.zip)) if a.check_only else dp.unpack(Path(a.zip), overwrite=a.overwrite)
    except dp.PackError as e:
        print(f"dừng: {e}")
        return 2
    print(f"{'kiểm' if a.check_only else 'giải nén'} xong: {len(man['files'])} file, commit {man['commit'][:7]}, "
          f"model {man['model']}@{man['model_digest'][:12]}, prompt_sha256 {man['prompt_sha256'][:12]}")
    print("Gói chứa nhãn người: không chia sẻ công khai.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
