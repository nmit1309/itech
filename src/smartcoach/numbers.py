"""
Numbers registry (reports/numbers_registry.csv): every number printed in the frozen documents, with the file, cell
and commit it comes from. Used by scripts/build_numbers_registry.py (draft rows) and scripts/check_numbers.py (check).

Token rules (what counts as "a number" in a document):
- text in `code spans`, fenced code, link targets and HTML comments is skipped (commit hashes, paths, file names);
- dates dd/mm/yyyy and times hh:mm are skipped;
- a token is a whitespace / bracket / ';' / '|' / '/' / '–' separated word that is fully numeric after stripping
  outer punctuation: optional sign (+, -, U+2212), digits, optional decimal part ('.' or Vietnamese ','), optional %.
  Words such as M4, C1, 3d-2, 3.5b, s42, E-main, p4_* are not numbers.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import yaml

REGISTRY_COLUMNS = ["id", "doc", "printed", "value", "unit", "scale", "decimals", "source_file", "locator",
                    "commit", "script", "match"]
IGNORE_COLUMNS = ["doc", "printed", "reason"]

_CODE_FENCE = re.compile(r"```.*?```", re.S)
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_LINK_TARGET = re.compile(r"\]\([^)]*\)")
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_DATE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{1,2}/\d{4}\b|\b\d{1,2}:\d{2}(?::\d{2})?\b")
_SPLIT = re.compile(r"[\s\[\](){};|/–—×=<>≤≥~≈→←*]+")
_NUM = re.compile(r"^(?P<sign>[+\-−]?)(?P<int>\d+)(?:(?P<sep>[.,])(?P<frac>\d+))?(?P<pct>%?)$")
_STRIP = ".,:;!?\"'“”…"
_IN_STRING = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")   # plain numbers inside rule text (YAML strings)
_ENUM = re.compile(r"^(\s*(?:#+\s*|>\s*)?)\d+(?:\.\d+)*[.)](?=\s)")


@dataclass(frozen=True)
class Token:
    printed: str
    value: float
    decimals: int
    pct: bool
    line: int


def parse_number(word: str) -> Optional[Token]:
    w = word.strip(_STRIP)
    m = _NUM.match(w)
    if not m:
        return None
    frac = m.group("frac") or ""
    # "1,437"-style thousands separators are not used in these documents; a ',' is a decimal comma
    v = float(f"{m.group('int')}.{frac}" if frac else m.group("int"))
    if m.group("sign") in ("-", "−"):
        v = -v
    return Token(printed=w, value=v, decimals=len(frac), pct=bool(m.group("pct")), line=0)


def clean_text(text: str) -> str:
    """Remove the parts of a document whose digits are not numbers (code, link targets, comments, dates)."""
    text = _CODE_FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = _COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = _CODE_SPAN.sub(" ", text)
    text = _LINK_TARGET.sub("]", text)
    text = _DATE.sub(" ", text)
    # heading and list numbering ("## 1. Title", "1. item", "### 4.2 ...") is structure, not a number
    return "\n".join(_ENUM.sub(r"\1", line) for line in text.split("\n"))


def extract_tokens(text: str) -> List[Token]:
    out: List[Token] = []
    for i, line in enumerate(clean_text(text).splitlines(), start=1):
        for word in _SPLIT.split(line):
            # a word with an inner '-' (3d-2, 2015-16, E-main) is not a number; a leading sign is kept
            if not word or ("-" in word.strip(_STRIP)[1:]):
                continue
            t = parse_number(word)
            if t is not None:
                out.append(Token(t.printed, t.value, t.decimals, t.pct, i))
    return out


# ---------------------------------------------------------------- sources and locators
def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return None if (isinstance(x, float) and math.isnan(x)) else float(x)
    if isinstance(x, str):
        try:
            v = float(x)
        except ValueError:
            return None
        return None if math.isnan(v) else v
    return None


def read_csv_rows(path: Path) -> Tuple[List[str], List[List[str]]]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    return rows[0], rows[1:]


def key_segment(k: Any) -> str:
    """One key of a key= locator. A key that itself holds '.' or '[' (e.g. a pandas quantile "0.5") is written in
    brackets, "[0.5]", so that the path stays splittable; plain keys are unchanged."""
    k = str(k)
    return f"[{k}]" if ("." in k or "[" in k or "]" in k) else k


def split_key(path: str) -> List[str]:
    """Inverse of the key= path built by flatten: split on '.', keeping bracketed segments whole."""
    out, buf, depth = [], "", 0
    for ch in path:
        if ch == "[" and depth == 0 and buf == "":
            depth = 1
            continue
        if ch == "]" and depth == 1:
            depth = 0
            continue
        if ch == "." and depth == 0:
            out.append(buf)
            buf = ""
            continue
        buf += ch
    if depth:
        raise ValueError(f"unclosed '[' in key path {path}")
    out.append(buf)
    return out


def flatten(obj: Any, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            seg = key_segment(k)
            yield from flatten(v, f"{prefix}.{seg}" if prefix else seg)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}.{i}" if prefix else str(i))
    else:
        yield prefix, obj


def load_structured(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    return yaml.safe_load(text)


RECORD_ID_COLUMNS = ("possession_id",)


def is_record_table(path: Path) -> bool:
    """A CSV with one row per possession / run (it has a record id column): no cell of it is a reported result."""
    if path.suffix != ".csv" or not path.exists():
        return False
    return any(c in RECORD_ID_COLUMNS for c in read_csv_rows(path)[0])


def source_values(path: Path) -> Iterator[Tuple[str, float]]:
    """Every numeric cell of a source file as (locator, value). Markdown sources give md_token locators."""
    if path.suffix == ".csv":
        header, rows = read_csv_rows(path)
        yield "rowcount", float(len(rows))
        for i, r in enumerate(rows):
            for j, cell in enumerate(r):
                v = _num(cell)
                if v is not None and j < len(header):
                    yield f"row={i};col={header[j]}", v
    elif path.suffix in (".json", ".yaml", ".yml"):
        for k, v in flatten(load_structured(path)):
            n = _num(v)
            if n is not None:
                yield f"key={k}", n
    elif path.suffix in (".md", ".txt"):
        for t in extract_tokens(path.read_text(encoding="utf-8")):
            yield f"md_token={t.printed}", t.value


def row_key(locator: str) -> str:
    """Group of a locator: CSV row, JSON/YAML parent key, or one md token (its own group)."""
    if locator.startswith("row="):
        return locator.split(";")[0]
    if locator.startswith("key="):
        parts = split_key(locator[4:])
        return "key=" + ".".join(key_segment(k) for k in parts[:-1])
    return locator


def label(locator: str) -> str:
    """What a cell means, independent of where it sits: the CSV column name, or the JSON/YAML key path. Two cells
    with the same value but different labels are different quantities."""
    if locator.startswith("row="):
        return "col=" + dict(p.split("=", 1) for p in locator.split(";"))["col"]
    return locator


def resolve(path: Path, locator: str) -> float:
    """Value at locator in path; raises KeyError when it is not there."""
    if locator == "rowcount":
        return float(len(read_csv_rows(path)[1]))
    if locator.startswith("row="):
        parts = dict(p.split("=", 1) for p in locator.split(";"))
        header, rows = read_csv_rows(path)
        v = _num(rows[int(parts["row"])][header.index(parts["col"])])
        if v is None:
            raise KeyError(locator)
        return v
    if locator.startswith("key="):
        keypath, _, nth = locator[4:].partition(";num=")
        obj = load_structured(path)
        for k in split_key(keypath):
            obj = obj[int(k)] if isinstance(obj, list) else obj[k]
        if nth:   # the nth number written inside a string value, e.g. "game_clock_start < 120" (rule text)
            found = _IN_STRING.findall(str(obj))
            if int(nth) >= len(found):
                raise KeyError(locator)
            return float(found[int(nth)])
        v = _num(obj)
        if v is None:
            raise KeyError(locator)
        return v
    if locator.startswith("md_token="):
        want = locator[len("md_token="):]
        for t in extract_tokens(path.read_text(encoding="utf-8")):
            if t.printed == want:
                return t.value
        raise KeyError(locator)
    raise ValueError(f"unknown locator {locator}")


def matches(source_value: float, printed_value: float, decimals: int, scale: float) -> bool:
    """True if the source value, scaled, prints as printed_value at that many decimals (half-up or half-even)."""
    x = source_value * scale
    tol = 0.5 * 10 ** (-decimals) + 1e-9 * max(1.0, abs(x))
    return abs(x - printed_value) <= tol


def read_registry(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def check_row(root: Path, row: Dict[str, str]) -> Optional[str]:
    """None if the source still gives the registered value; else the reason."""
    path = root / row["source_file"]
    if not path.exists():
        return f"missing source {row['source_file']}"
    try:
        v = resolve(path, row["locator"])
    except (KeyError, IndexError, ValueError) as e:
        return f"locator {row['locator']} not found ({e})"
    if not matches(v, float(row["value"]), int(row["decimals"]), float(row["scale"])):
        return f"source gives {v} (x{row['scale']}), registry {row['value']}"
    return None


# ---------------------------------------------------------------- documents and sections of documents
# A key of configs/numbers_scope.yaml `docs` is a file ("reports/x.md") or a section of one ("reports/x.md#d48",
# with `file:` and `section:` the exact heading line). A section document holds the lines from its heading to the
# next heading of the same or a higher level, minus sections nested in it that are documents of their own; the file
# document holds every line not in a section document. The same printed number can then have different sources in
# different sections of one file. Lines left out are blanked, so token line numbers stay those of the file.
_HEADING = re.compile(r"^(#{1,6})\s")


def doc_file(doc: str, spec: Optional[Dict[str, Any]] = None) -> str:
    return (spec or {}).get("file") or doc.split("#", 1)[0]


def section_range(lines: List[str], heading: str) -> Tuple[int, int]:
    hits = [i for i, ln in enumerate(lines) if ln.strip() == heading.strip()]
    m = _HEADING.match(heading.strip())
    if len(hits) != 1 or m is None:
        raise ValueError(f"section heading must be a markdown heading found exactly once: {heading!r} ({len(hits)})")
    level, start = len(m.group(1)), hits[0]
    for j in range(start + 1, len(lines)):
        h = _HEADING.match(lines[j])
        if h and len(h.group(1)) <= level:
            return start, j
    return start, len(lines)


def doc_text(root: Path, doc: str, specs: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    specs = specs or {}
    rel = doc_file(doc, specs.get(doc))
    lines = (root / rel).read_text(encoding="utf-8").splitlines()
    ranges = {d: section_range(lines, s["section"]) for d, s in specs.items()
              if s.get("section") and doc_file(d, s) == rel}
    own = ranges.get(doc, (0, len(lines)))
    keep = set(range(*own))
    for d, (a, b) in ranges.items():
        if d != doc and own[0] <= a and b <= own[1] and (a, b) != own:
            keep -= set(range(a, b))
    return "\n".join(ln if i in keep else "" for i, ln in enumerate(lines))


def doc_exists(root: Path, doc: str, specs: Optional[Dict[str, Dict[str, Any]]] = None) -> bool:
    return (root / doc_file(doc, (specs or {}).get(doc))).exists()


def scan_docs(root: Path, docs: List[str], specs: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, List[Token]]:
    return {d: extract_tokens(doc_text(root, d, specs)) for d in docs}


def unregistered(tokens: Dict[str, List[Token]], registry: List[Dict[str, str]],
                 ignore: List[Dict[str, str]]) -> List[Tuple[str, Token]]:
    known = {(r["doc"], r["printed"]) for r in registry} | {(r["doc"], r["printed"]) for r in ignore}
    return [(d, t) for d, ts in tokens.items() for t in ts if (d, t.printed) not in known]
