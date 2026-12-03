"""
Compare a rerun of the PBP join (lần nối 2, scripts/join_pbp_3d0_v2.py) with the locked run 2:
gates G1/G2/G3 (value, n, of, pass) from summary.json, and the sha256 of every file in
reports/3d0/2c_v2/output_sha256.txt. summary.json records the git commit of its run, so it is compared
byte-wise and also without the keys that change with every run (compare_outputs.VOLATILE_KEYS).

  python scripts/compare_join_run2.py <rerun dir>          # e.g. repro/manual_join_run2/<stamp>
Prints KHỚP / LỆCH per line; exit 1 if a gate or a file other than summary.json's run keys differs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTING = ROOT / "reports/3d0/2c_v2/output_sha256.txt"
LOCKED_SUMMARY = ROOT / "reports/3d0/2c_v2/summary.json"
GATES = ("g1_matched_ending", "g2_games_exact", "g3_offense_mismatch")


def _co():
    spec = importlib.util.spec_from_file_location("compare_outputs", ROOT / "scripts/compare_outputs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(got_dir: Path) -> int:
    co = _co()
    bad = 0
    ref = json.loads(LOCKED_SUMMARY.read_text(encoding="utf-8"))
    got_p = got_dir / "summary.json"
    if not got_p.exists():
        print(f"LỆCH summary.json (thiếu trong {got_dir})")
        return 1
    got = json.loads(got_p.read_text(encoding="utf-8"))
    print(f"run khóa: commit {ref.get('git', {}).get('commit', '?')[:7]}; run mới: commit "
          f"{got.get('git', {}).get('commit', '?')[:7] if isinstance(got.get('git'), dict) else '?'}")
    for g in (*GATES, "all_pass"):
        r, n = ref["gate"].get(g), got.get("gate", {}).get(g)
        ok = r == n
        bad += not ok
        show = (lambda x: x if not isinstance(x, dict) else
                f"{x.get('value')} ({x.get('n', '')}/{x.get('of', '')}), pass={x.get('pass')}")
        print(f"{'KHỚP' if ok else 'LỆCH'} gate {g}: khóa {show(r)} | mới {show(n)}")
    files = co.listing(LISTING)
    for name, h in files.items():
        p = got_dir / name
        gh = co.sha256(p) if p.exists() else "missing"
        if gh == h:
            co.say(True, name, "sha256 trùng")
        elif name == "summary.json" and p.exists():
            same = co.strip_volatile(ref) == co.strip_volatile(got)
            bad += not same
            co.say(same, name, "sha256 khác vì commit của lần chạy; nội dung còn lại trùng" if same
                   else "nội dung khác ngoài khóa commit/thời gian")
        else:
            bad += 1
            co.say(False, name, "thiếu file" if gh == "missing" else "sha256 khác")
    print("KẾT LUẬN: " + ("KHỚP với run 2 đã khóa" if bad == 0 else f"LỆCH ở {bad} mục"))
    return 0 if bad == 0 else 1


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    d = Path(sys.argv[1])
    return compare(d if d.is_absolute() else Path.cwd() / d)


if __name__ == "__main__":
    raise SystemExit(main())
