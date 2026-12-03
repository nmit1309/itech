"""
Compare reproduced files with the committed sha256 listing of the locked run (used by scripts/reproduce.sh).

Usage:
  python scripts/compare_outputs.py <listing> <dir> <file> [<file> ...] [--prefix crossfit_run1/]
    every <file> in <dir> must have the sha256 the listing records for prefix + name; exit 1 otherwise.
  python scripts/compare_outputs.py --text <expected> <got> [--skip-got N]
    the two text files must be equal after dropping N leading lines of <got> (e.g. a paper header).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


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


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--skip-got", type=int, default=0)
    ap.add_argument("--prefix", default="")
    ap.add_argument("args", nargs="+")
    a = ap.parse_args()
    if a.text:
        exp = Path(a.args[0]).read_text(encoding="utf-8").splitlines()
        got = Path(a.args[1]).read_text(encoding="utf-8").splitlines()[a.skip_got:]
        same = exp == got
        print(f"{'SAME' if same else 'DIFFERENT'}: {a.args[1]} vs {a.args[0]} ({len(got)} lines compared)")
        return 0 if same else 1
    ref = listing(Path(a.args[0]))
    d = Path(a.args[1])
    bad = 0
    for name in a.args[2:]:
        got = sha256(d / name) if (d / name).exists() else "missing"
        ok = got == ref.get(a.prefix + name)
        bad += not ok
        print(f"{'SAME' if ok else 'DIFFERENT'} {name}")
    print(f"{len(a.args) - 2 - bad}/{len(a.args) - 2} files identical to {a.args[0]}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
