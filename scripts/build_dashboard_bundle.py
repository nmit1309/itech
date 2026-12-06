"""
Dựng bundle dashboard Giai đoạn 4B vào outputs/dashboard_bundle/ (gitignore: chứa nhãn người, không công khai).

Chỉ đọc artifact đã đóng băng (OOF 3d-1, dự đoán khóa M4 3.5b, SHAP run2, kết quả 3d-2, sổ số liệu); không gọi
model, không tính SHAP mới. Trạng thái git được chụp TRƯỚC khi tạo thư mục output; cây phải sạch (dirty=false).
Chi tiết kiểm tra: src/smartcoach/dashboard/bundle.py.

Usage (từ smartcoach-model/, khoảng 10-20 s):
  python scripts/build_dashboard_bundle.py                 # từ chối nếu bundle đã có
  python scripts/build_dashboard_bundle.py --replace       # xóa bundle cũ (gitignore) rồi dựng lại
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from smartcoach.dashboard.bundle import BUNDLE_DIR, BundleError, build_bundle
from smartcoach.training import weak_baselines as wb


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BUNDLE_DIR))
    ap.add_argument("--replace", action="store_true", help="remove an existing bundle first")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        if not args.replace:
            print(f"{out} exists; use --replace to rebuild")
            return 2
        if not wb.is_git_ignored(out):
            print(f"{out} is not gitignored; refusing to delete it")
            return 2
        shutil.rmtree(out)
    t0 = time.perf_counter()
    snap = wb.prepare_output_dir(out)   # git snapshot first, then mkdir; refuses a dirty tree / tracked dir
    try:
        res = build_bundle(out, snap)
    except BundleError as e:
        shutil.rmtree(out, ignore_errors=True)
        print(f"BUILD STOPPED: {e}")
        return 1
    m = res.manifest
    print(f"bundle: {out} from {m['git']['commit']} (dirty={m['git']['dirty']})")
    for k, v in m["counts"].items():
        print(f"  {k}: {v}")
    print(f"  demo cells: {m['demo']['cells']}")
    print(f"  demo shortfall: {m['demo']['shortfall'] or 'none'}")
    print(f"  attack direction normalized: {m['attack_direction']['normalized']} "
          f"({m['attack_direction']['attacks_towards']})")
    print(f"  set b max |SHAP prob - locked prob|: {m['m4b0_checks']['set_b_max_abs_diff_shap_vs_locked']:.2e}")
    print(f"done in {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
