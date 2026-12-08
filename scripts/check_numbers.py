"""
Check the numbers registry (reports/numbers_registry.csv) against its sources and the documents.

Fails (exit 1) when, for a strict document of configs/numbers_scope.yaml:
  1. a registry row's source file no longer gives the registered value (rounding tolerance: half a unit of the
     last printed decimal), or the locator is gone;
  2. a registry row's source file changed after the commit recorded for it (only when git history is available);
  3. a number token of the document is neither in the registry nor in reports/numbers_ignore.csv;
  4. a registry or ignore row names a number that is no longer in its document (stale row);
  5. a registry row of a document takes its number from a file in that document's `forbidden_sources`
     (e.g. the D48 section of reports/4b_llm_auto_metrics.md may not take "2" from the failure-reason counts).
A document may be a section of a file ("file.md#name" with `file:` and `section:`, numbers.doc_text).
Inventory documents are only counted (unregistered tokens are warnings).

After the tag v1.0-results, changing a registered number needs a new entry in reports/deviations.md; new numbers
(e.g. kappa of the blind pack, metric v2) are new rows and a new tag v1.1-results.

Usage (from smartcoach-model/):
  python scripts/check_numbers.py                 # summary, exit 0 / 1; the last line is 'exit code: <n>'
  python scripts/check_numbers.py --verbose       # every failure
  python scripts/check_numbers.py --root <dir>    # check another checkout (e.g. a fresh clone)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import yaml

from smartcoach import numbers as nb

ROOT = Path(__file__).resolve().parents[1]


def git_changed_since(root: Path, commit: str, rel: str) -> bool | None:
    """True if rel differs from its state at commit; None when git cannot tell (no repo, unknown commit)."""
    if not commit or commit in ("untracked",) or commit.endswith("-dirty"):
        return True if commit else None
    r = subprocess.run(["git", "diff", "--quiet", commit, "--", rel], cwd=root, capture_output=True)
    if r.returncode not in (0, 1):
        return None
    return r.returncode == 1


def forbidden_sources(registry: List[Dict[str, str]], docs: Dict[str, dict]) -> List[str]:
    """Registry rows whose source file is listed in their document's `forbidden_sources`."""
    out = []
    for r in registry:
        banned = set((docs.get(r["doc"]) or {}).get("forbidden_sources", []))
        if r["source_file"] in banned:
            out.append(f"{r['id']} {r['doc']} '{r['printed']}': source {r['source_file']} is forbidden for this document")
    return out


def run(root: Path, check_git: bool = True) -> Dict[str, object]:
    scope = yaml.safe_load((root / "configs" / "numbers_scope.yaml").read_text(encoding="utf-8"))
    registry = nb.read_registry(root / "reports" / "numbers_registry.csv")
    ignore_p = root / "reports" / "numbers_ignore.csv"
    ignore = nb.read_registry(ignore_p) if ignore_p.exists() else []
    docs = scope["docs"]
    strict = [d for d, s in docs.items() if s.get("scope") == "strict" and nb.doc_exists(root, d, docs)]
    inventory = [d for d, s in docs.items() if s.get("scope") == "inventory" and nb.doc_exists(root, d, docs)]

    value_fail: List[str] = []
    git_fail: List[str] = []
    checked_git: Dict[str, bool | None] = {}
    for row in registry:
        why = nb.check_row(root, row)
        if why:
            value_fail.append(f"{row['id']} {row['doc']} '{row['printed']}': {why}")
        if check_git:
            key = (row["commit"], row["source_file"])
            if key not in checked_git:
                checked_git[key] = git_changed_since(root, row["commit"], row["source_file"])
            if checked_git[key]:
                git_fail.append(f"{row['id']} {row['source_file']} changed after {row['commit']}")

    tokens = nb.scan_docs(root, strict, docs)
    unreg = nb.unregistered(tokens, registry, ignore)
    present = {(d, t.printed) for d, ts in tokens.items() for t in ts}
    stale = [f"{r['doc']} '{r['printed']}'" for r in registry + ignore
             if r["doc"] in strict and (r["doc"], r["printed"]) not in present]
    orphan_docs = sorted({r["doc"] for r in registry} - set(strict))
    forbidden = forbidden_sources(registry, docs)

    inv = {}
    for d, ts in nb.scan_docs(root, inventory, docs).items():
        inv[d] = {"tokens": len(ts), "distinct": len({t.printed for t in ts})}

    ok = not (value_fail or git_fail or unreg or stale or orphan_docs or forbidden)
    return {"ok": ok, "registry_rows": len(registry), "ignore_rows": len(ignore), "strict_docs": strict,
            "strict_tokens": sum(len(v) for v in tokens.values()),
            "strict_distinct": sum(len({t.printed for t in v}) for v in tokens.values()),
            "value_fail": value_fail, "git_fail": sorted(set(git_fail)),
            "git_checked": any(v is not None for v in checked_git.values()),
            "unregistered": [f"{d}:{t.line} {t.printed}" for d, t in unreg], "stale": stale,
            "orphan_docs": orphan_docs, "forbidden_source": forbidden, "inventory": inv}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--no-git", action="store_true", help="skip the 'source changed since commit' check")
    ap.add_argument("--json", help="also write the result to this file")
    args = ap.parse_args()
    res = run(Path(args.root), check_git=not args.no_git)
    print(f"registry rows: {res['registry_rows']}  ignored (with reason): {res['ignore_rows']}")
    print(f"strict documents: {len(res['strict_docs'])}, number tokens {res['strict_tokens']} "
          f"({res['strict_distinct']} distinct per document)")
    for k in ("value_fail", "git_fail", "unregistered", "stale", "orphan_docs", "forbidden_source"):
        items = res.get(k, [])
        print(f"  {k}: {len(items)}")
        if items and args.verbose:
            for x in items:
                print(f"    {x}")
    if not res["git_checked"]:
        print("  (git history not available: source-changed check skipped)")
    inv = res["inventory"]
    print(f"inventory documents (not frozen, warnings only): {len(inv)}, "
          f"{sum(v['distinct'] for v in inv.values())} distinct number tokens not in the registry")
    print("PASS" if res["ok"] else "FAIL")
    if args.json:
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    code = 0 if res["ok"] else 1
    # last line, so the result survives a pipe (`| tail`) that drops the exit status (D38)
    print(f"exit code: {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
