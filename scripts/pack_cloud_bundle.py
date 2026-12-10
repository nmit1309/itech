"""Đóng gói bundle dashboard cho Streamlit Community Cloud (hướng B, src/smartcoach/dashboard/remote.py).

    python scripts/pack_cloud_bundle.py [--out outputs/cloud_bundle.zip] [--with-tracking]

Gồm outputs/dashboard_bundle/ và outputs/llm/cache/ (văn bản LLM đã cache; cache_only: true nên Cloud không gọi AI).
--with-tracking thêm data/real/possessions_unlabeled.pkl (~68 MB, dữ liệu SportVU) để xem quỹ đạo pha ngoài demo.
File zip chứa NHÃN NGƯỜI: chỉ để ở chỗ lưu trữ riêng tư, không commit (outputs/ trong .gitignore).
In ra sha256 để dán vào Secrets (SMARTCOACH_BUNDLE_SHA256)."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = ("outputs/dashboard_bundle", "outputs/llm/cache")
TRACKING = "data/real/possessions_unlabeled.pkl"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="outputs/cloud_bundle.zip")
    ap.add_argument("--with-tracking", action="store_true")
    a = ap.parse_args(argv)

    if not (ROOT / DIRS[0] / "manifest.json").exists():
        print(f"thiếu {DIRS[0]}/manifest.json: dựng bundle trước", file=sys.stderr)
        return 2
    files = [p for d in DIRS if (ROOT / d).exists() for p in sorted((ROOT / d).rglob("*")) if p.is_file()]
    if a.with_tracking:
        files.append(ROOT / TRACKING)
    out = (ROOT / a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # thời gian cố định để cùng nội dung cho cùng sha256
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(ROOT).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"{out}  ({len(files)} file, {out.stat().st_size / 1e6:.1f} MB)")
    print(f"SMARTCOACH_BUNDLE_SHA256 = \"{sha}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
