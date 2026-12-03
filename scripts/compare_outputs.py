"""
Compare reproduced files with the locked run (used by scripts/reproduce.sh). Every line says KHỚP (match) or
LỆCH (differs); exit 1 if anything differs.

Usage:
  python scripts/compare_outputs.py <listing> <dir> <file> [<file> ...] [--prefix crossfit_run1/]
      every <file> in <dir> must have the sha256 the listing records for prefix + name (byte-identical).
  python scripts/compare_outputs.py --text <expected> <got> [--skip-got N]
      the two text files must be equal after dropping N leading lines of <got> (e.g. a paper header).
  python scripts/compare_outputs.py --dirs <locked_dir> <got_dir> <file> [<file> ...]
      byte-identical, or else the same content: .json after dropping keys that change with every run
      (VOLATILE_KEYS: commit, time, paths), .csv as tables (exact values). Says which of the two it was.
  python scripts/compare_outputs.py --sha-json <name: sha256 json> <dir> [<dir> ...]
      every "relative/path": sha256 entry of the json (e.g. reports/3.5b-B0/checkpoint_sha256.json), looked up in
      the dirs in order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

VOLATILE_KEYS = {"commit", "git", "git_commit", "dirty", "time", "timestamp", "started", "finished", "seconds",
                 "elapsed_s", "date", "created", "out", "out_dir", "output_dir", "path", "cwd", "python", "argv",
                 "filled_sheet"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listing(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(maxsplit=1)
            out[name.strip().lstrip("*")] = h
    return out


def strip_volatile(obj):
    if isinstance(obj, dict):
        return {k: strip_volatile(v) for k, v in obj.items() if k not in VOLATILE_KEYS}
    if isinstance(obj, list):
        return [strip_volatile(v) for v in obj]
    return obj


def same_content(ref: Path, got: Path) -> tuple[bool, str]:
    """(match, how): bytes, else json without volatile keys, else csv as a table."""
    if not got.exists():
        return False, "thiếu file"
    if sha256(ref) == sha256(got):
        return True, "trùng byte"
    if ref.suffix == ".json":
        a = strip_volatile(json.loads(ref.read_text(encoding="utf-8")))
        b = strip_volatile(json.loads(got.read_text(encoding="utf-8")))
        return (a == b), "trùng nội dung json (bỏ khóa thay đổi theo lần chạy)" if a == b else "json khác"
    if ref.suffix == ".csv":
        a, b = pd.read_csv(ref), pd.read_csv(got)
        if list(a.columns) != list(b.columns) or a.shape != b.shape:
            return False, f"cột/kích thước khác {a.shape} vs {b.shape}"
        ok = a.equals(b)
        return ok, "trùng bảng (byte khác)" if ok else "giá trị khác"
    return False, "byte khác"


def say(ok: bool, name: str, how: str = "") -> None:
    print(f"{'KHỚP' if ok else 'LỆCH'} {name}" + (f" ({how})" if how else ""))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--dirs", action="store_true")
    ap.add_argument("--sha-json", action="store_true")
    ap.add_argument("--skip-got", type=int, default=0)
    ap.add_argument("--prefix", default="")
    ap.add_argument("args", nargs="+")
    a = ap.parse_args()
    if a.text:
        exp = Path(a.args[0]).read_text(encoding="utf-8").splitlines()
        got = Path(a.args[1]).read_text(encoding="utf-8").splitlines()[a.skip_got:]
        same = exp == got
        say(same, f"{a.args[1]} vs {a.args[0]}", f"{len(got)} dòng")
        return 0 if same else 1
    if a.sha_json:
        ref = json.loads(Path(a.args[0]).read_text(encoding="utf-8"))
        dirs = [Path(x) for x in a.args[1:]]
        bad = 0
        for name, h in ref.items():
            hit = next((d / name for d in dirs if (d / name).exists()), None)
            got = sha256(hit) if hit else "missing"
            bad += got != h
            say(got == h, name, "thiếu file" if got == "missing" else "")
        print(f"{len(ref) - bad}/{len(ref)} KHỚP với {a.args[0]}")
        return 0 if bad == 0 else 1
    if a.dirs:
        ref_dir, got_dir = Path(a.args[0]), Path(a.args[1])
        bad = 0
        for name in a.args[2:]:
            ok, how = same_content(ref_dir / name, got_dir / name)
            bad += not ok
            say(ok, name, how)
        print(f"{len(a.args) - 2 - bad}/{len(a.args) - 2} KHỚP với {ref_dir}")
        return 0 if bad == 0 else 1
    ref = listing(Path(a.args[0]))
    d = Path(a.args[1])
    bad = 0
    for name in a.args[2:]:
        got = sha256(d / name) if (d / name).exists() else "missing"
        ok = got == ref.get(a.prefix + name)
        bad += not ok
        say(ok, name)
    print(f"{len(a.args) - 2 - bad}/{len(a.args) - 2} KHỚP với {a.args[0]}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
