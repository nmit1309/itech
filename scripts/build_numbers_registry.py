"""
Draft the numbers registry: for each number token of the strict documents (configs/numbers_scope.yaml), find the
source cell that prints as that token. Order: reports/numbers_manual.csv (explicit source, written by hand), then
the document's own sources in order (auto). Tokens listed in reports/numbers_ignore.csv (structure, not results)
are skipped. Prints the tokens with no source; writes reports/numbers_registry.csv only when there are none
(or with --allow-unmatched, for inspection).

Usage (from smartcoach-model/, sources committed first so that the commit column is right):
  python scripts/build_numbers_registry.py
"""

from __future__ import annotations

import argparse
import math
import glob
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from smartcoach import numbers as nb

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "configs" / "numbers_scope.yaml"
REGISTRY = ROOT / "reports" / "numbers_registry.csv"
MANUAL = ROOT / "reports" / "numbers_manual.csv"
IGNORE = ROOT / "reports" / "numbers_ignore.csv"


def last_commit(rel: str) -> str:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    if not tracked:
        return "untracked"
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode != 0
    h = subprocess.run(["git", "log", "-1", "--format=%h", "--", rel], cwd=ROOT, capture_output=True,
                       text=True).stdout.strip()
    return h + ("-dirty" if dirty else "")


def keep_registered(rows: List[dict]) -> List[dict]:
    """
    Append-only after v1.0-results: a (doc, printed) already in the registry keeps its row (id, value, source,
    locator, scale, match); only the commit column is refreshed. New tokens get new ids after the largest existing
    id number. Registered tokens that left their document are reported (check_numbers then fails on them).
    """
    if not REGISTRY.exists():
        return rows
    old = {(r["doc"], r["printed"]): r for r in nb.read_registry(REGISTRY)}
    nxt = max((int(r["id"].rsplit("-", 1)[1]) for r in old.values()), default=0) + 1
    out, new_ids = [], []
    for r in rows:
        prev = old.get((r["doc"], r["printed"]))
        if prev is not None:
            kept = {k: prev[k] for k in nb.REGISTRY_COLUMNS}
            kept["commit"] = r["commit"] if r["source_file"] == prev["source_file"] else last_commit(prev["source_file"])
            if (r["source_file"], r["locator"]) != (prev["source_file"], prev["locator"]):
                print(f"KEPT REGISTERED SOURCE {prev['id']} {r['doc']} {r['printed']}: "
                      f"{prev['source_file']} {prev['locator']} (auto now: {r['source_file']} {r['locator']})")
            out.append(kept)
        else:
            r = {**r, "id": f"{Path(r['doc']).stem}-{nxt:04d}"}
            nxt += 1
            new_ids.append(f"{r['id']} {r['printed']}")
            out.append(r)
    gone = set(old) - {(r["doc"], r["printed"]) for r in rows}
    for k in sorted(gone):
        print(f"REGISTERED TOKEN NO LONGER IN DOC {old[k]['id']} {k[0]} {k[1]}")
    print(f"{len(out) - len(new_ids)} registered rows kept, {len(new_ids)} new: {new_ids}")
    return out


def script_for(rel: str, scripts: Dict[str, str]) -> str:
    best = max((p for p in scripts if rel.startswith(p)), key=len, default=None)
    return scripts[best] if best else ""


def expand(patterns: List[str]) -> List[str]:
    out: List[str] = []
    for p in patterns:
        for f in sorted(glob.glob(str(ROOT / p))):
            rel = Path(f).relative_to(ROOT).as_posix()
            if rel not in out:
                out.append(rel)
    return out


def is_small(tok: nb.Token) -> bool:
    """Integers up to 100 that are not % (section numbers, thresholds, seeds, small counts): never matched alone."""
    return tok.decimals == 0 and not tok.pct and abs(tok.value) <= 100


def build_index(sources: List[str], cache, root: Path = ROOT) -> Dict[tuple, List[tuple]]:
    """
    (decimals, round(value * scale * 10^decimals)) -> [(order, rel, loc, scale, exact_integer, scaled_value)],
    decimals 0..4. Record-level tables (one row per possession / run, nb.is_record_table) are not indexed: their
    cells (ids, event numbers, clock diffs of single runs) have no label tying them to a printed result, so any
    match there is a coincidence; a number from such a table needs a manual row.
    """
    idx: Dict[tuple, List[tuple]] = {}
    for si, rel in enumerate(sources):
        if nb.is_record_table(root / rel):
            continue
        if rel not in cache:
            cache[rel] = list(nb.source_values(root / rel))
        for li, (loc, v) in enumerate(cache[rel]):
            o = si * 10**7 + li
            for scale in (1.0, 100.0):
                x = v * scale
                for d in range(5):
                    y = x * 10**d
                    keys = {math.floor(y + 0.5)}
                    if abs((y % 1) - 0.5) < 1e-6:
                        keys |= {math.floor(y), math.ceil(y)}
                    exact = d == 0 and scale == 1.0 and abs(x - round(x)) < 1e-9
                    for k in keys:
                        idx.setdefault((d, int(k)), []).append((o, rel, loc, scale, exact, x))
    return idx


def agrees_closer(x: float, t: nb.Token) -> bool:
    """True if the scaled source value agrees with the printed token to one decimal more than printed."""
    return abs(x - t.value) <= 0.5 * 10 ** -(t.decimals + 1) + 1e-9 * max(1.0, abs(x))


def match_line(toks: List[nb.Token], idx, table_row: bool, context: List[nb.Token] = ()) -> Tuple[Dict[str, tuple], List[nb.Token]]:
    """
    Anchor the tokens of one document line to source rows: greedily take the source row (CSV row, JSON parent key)
    that covers most of the line's tokens (>= 2 with a non-small token, or >= 3 small ones), so that a share and its
    interval come from the same row. Left-overs with decimals or > 100 take their first single match; small integers
    left over are returned unmatched (they need a manual row or an ignore reason).

    Context, not value alone (D40):
    - a cell that prints as the token only after rounding is not used for a row anchor when another cell agrees with
      the token to one more decimal (e.g. -0.066 must not anchor "-0,07" when a cell holds -0.0699);
    - a single (unanchored) match is refused when cells with DIFFERENT labels (CSV column name / key path) print the
      same value: the value alone cannot say which quantity the document means.
    """
    groups: Dict[tuple, Dict[str, tuple]] = {}
    order: Dict[tuple, int] = {}
    close: Dict[tuple, Dict[str, bool]] = {}
    allt = {t.printed: t for t in list(context) + list(toks)}
    for t in allt.values():
        if is_small(t) and not table_row:
            continue  # small integers in prose are never matched automatically
        key = (t.decimals, int(math.floor(t.value * 10**t.decimals + 0.5)))
        prefer = 100.0 if t.pct else 1.0
        for o, rel, loc, scale, exact, x in sorted(idx.get(key, []), key=lambda e: (e[0], e[3] != prefer)):
            if t.decimals == 0 and not t.pct and not exact:
                continue
            g = (rel, nb.row_key(loc))
            order[g] = min(order.get(g, o), o)
            if t.printed not in groups.setdefault(g, {}):
                groups[g][t.printed] = (rel, loc, scale)
                close.setdefault(g, {})[t.printed] = agrees_closer(x, t)
    # labels of every candidate cell, taken BEFORE the rounding filter below (the filter is for row anchors only)
    labels = {p: {nb.label(groups[g][p][1]) for g in groups if p in groups[g]} for p in allt}
    for p in allt:
        if any(close[g].get(p) for g in groups if p in groups[g]):
            for g in groups:
                if p in groups[g] and not close[g][p]:
                    del groups[g][p]   # a closer cell exists elsewhere: this one only matches by rounding
    out: Dict[str, tuple] = {}
    pending = {t.printed: t for t in toks}
    while pending:
        best, cov = None, 0
        for g, hits in groups.items():
            if not any(p in pending for p in hits):
                continue
            c = list(hits)  # tokens of the whole line (already registered ones too) anchor the row
            ok = len(c) >= 3 or (len(c) >= 2 and any(not is_small(allt[p]) for p in c))
            if ok and (len(c) > cov or (len(c) == cov and order[g] < order[best])):
                best, cov = g, len(c)
        if best is None:
            break
        for p, hit in groups[best].items():
            if p in pending:
                out[p] = hit + ("auto_row",)
                del pending[p]
    left = []
    for p, t in pending.items():
        single = [(order[g], hits[p]) for g, hits in groups.items() if p in hits]
        if len(labels.get(p, set())) > 1:
            left.append(t)   # same value, different quantities: needs a manual row
            continue
        if single and not is_small(t):
            out[p] = min(single)[1] + ("auto_single",)
        else:
            left.append(t)
    return out, left


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unmatched", action="store_true")
    args = ap.parse_args()
    scope = yaml.safe_load(SCOPE.read_text(encoding="utf-8"))
    manual = nb.read_registry(MANUAL) if MANUAL.exists() else []
    ignore = nb.read_registry(IGNORE) if IGNORE.exists() else []
    ignored = {(r["doc"], r["printed"]) for r in ignore}
    man = {(r["doc"], r["printed"]): r for r in manual}
    # tokens already registered keep their source (append-only): stricter matching rules apply to new tokens only
    registered = {(r["doc"], r["printed"]): r for r in nb.read_registry(REGISTRY)} if REGISTRY.exists() else {}
    cache: Dict[str, List[Tuple[str, float]]] = {}
    commits: Dict[str, str] = {}
    indexes: Dict[tuple, dict] = {}
    rows, missing = [], []
    for doc, spec in scope["docs"].items():
        if spec.get("scope") != "strict" or not nb.doc_exists(ROOT, doc, scope["docs"]):
            continue
        sources = expand(spec.get("sources", []))
        key = tuple(sources)
        if key not in indexes:
            indexes[key] = build_index(sources, cache)
        idx = indexes[key]
        seen = set()
        slug = Path(doc).stem
        text = nb.doc_text(ROOT, doc, scope["docs"])   # a section document: only its own lines (numbers.doc_text)
        lines = text.splitlines()
        by_line: Dict[int, List[nb.Token]] = {}
        line_all: Dict[int, List[nb.Token]] = {}
        for tok in nb.extract_tokens(text):
            line_all.setdefault(tok.line, []).append(tok)
            if tok.printed in seen or (doc, tok.printed) in ignored:
                continue
            seen.add(tok.printed)
            by_line.setdefault(tok.line, []).append(tok)
        for line, toks in sorted(by_line.items()):
            found: Dict[str, tuple] = {}
            rest = []
            for tok in toks:
                if (doc, tok.printed) in man:
                    m = man[(doc, tok.printed)]
                    found[tok.printed] = (m["source_file"], m["locator"], float(m["scale"]), "manual")
                elif (doc, tok.printed) in registered:
                    m = registered[(doc, tok.printed)]
                    found[tok.printed] = (m["source_file"], m["locator"], float(m["scale"]), m["match"])
                else:
                    rest.append(tok)
            auto, left = match_line(rest, idx, lines[line - 1].lstrip().startswith("|"),
                                     line_all[line])
            found.update(auto)
            missing.extend((doc, t) for t in left)
            for tok in toks:
                if tok.printed not in found:
                    continue
                rel, loc, scale, how = found[tok.printed]
                if rel not in commits:
                    commits[rel] = last_commit(rel)
                rows.append({"id": f"{slug}-{len(rows) + 1:04d}", "doc": doc, "printed": tok.printed,
                             "value": tok.value, "unit": "%" if tok.pct else ("" if scale == 1 else "x100"),
                             "scale": scale, "decimals": tok.decimals, "source_file": rel, "locator": loc,
                             "commit": commits[rel], "script": script_for(rel, scope["scripts"]), "match": how})
    for doc, tok in missing:
        print(f"NO SOURCE {doc}:{tok.line} {tok.printed}")
    print(f"{len(rows)} rows, {len(missing)} tokens without a source, {len(ignore)} ignored")
    if missing and not args.allow_unmatched:
        return 1
    rows = keep_registered(rows)
    nb.write_rows(REGISTRY, rows, nb.REGISTRY_COLUMNS)
    print(f"wrote {REGISTRY.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
