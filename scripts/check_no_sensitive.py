#!/usr/bin/env python3
r"""Fail if a file that git would commit (or a notebook's outputs) holds sensitive data.

Rules (GH-ITECH, nguyên tắc 3):
  - path: human labels, blind-pack keys, LLM rating key/sheets, dashboard bundles, demo packs, fresh-clone checks,
    secrets/.env, docs/ui mockups, raw tracking / play-by-play and data derived from it, venv/cache/demo_test/
    _to_delete, the nested smartcoach-model repo;
  - size: any file over 50 MB;
  - content: API-key-like strings, e-mail addresses, personal paths (drive letter + \Users\<name>, /Users/<name>, /home/<name>),
    blind-pack ids (read from the local, gitignored blind key when present), human-label tables
    (a header with final_label / human_label / label_a / label_b), names from an optional local list.

Usage (from the repo root):
  python scripts/check_no_sensitive.py                      # files in the index: tracked + staged
  python scripts/check_no_sensitive.py --repo <clone>       # another checkout (e.g. a fresh clone)
  python scripts/check_no_sensitive.py --notebook-outputs notebooks/*.ipynb   # only the outputs of notebooks

Exit code 0 = clean, 1 = at least one finding. Findings print the path, the rule and at most 4 characters of a match.

Optional local files (gitignored, never committed):
  .sensitive_names       one personal name per line (annotators, raters), matched case-insensitively
  .sensitive_allowlist   "path<TAB>rule<TAB>reason" for a reviewed exception
Blind key looked up at: <repo>/smartcoach-model/data/annotations/blind_key/blind_key_v1.csv,
  <repo>/data/annotations/blind_key/blind_key_v1.csv, or --blind-key <path>.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 50 * 1024 * 1024

PATH_RULES = [
    ("human_labels", r"(^|/)labels_[^/]*\.csv$|(^|/)train_labeled[^/]*\.csv$|(^|/)labeling_sheet[^/]*\.csv$"
                     r"|(^|/)data/annotations/|stage2_labels|(^|/)unclear_possessions\.csv$"),
    ("blind_key", r"blind_key|review_v2_key|blind_ids?[^/]*\.(csv|txt|json)$|exposed_[^/]*\.csv$"),
    ("llm_rating_key", r"(^|/)private/|(^|/)key\.csv$|(^|/)rating_[AB][^/]*\.csv$|(^|/)outputs/llm_eval/"),
    ("dashboard_bundle", r"dashboard_bundle|dashboard_screens|demo_pack_[^/]*\.zip$|fresh_clone_check|\.demo_unpack_tmp"),
    ("secret_file", r"(^|/)\.env(\.[^/]*)?$|secrets\.toml$|(^|/)\.sensitive_(names|allowlist)$"),
    ("ui_mockup", r"(^|/)docs/ui/"),
    ("raw_or_derived_data", r"tracking_data_clean|sequences_raw\.pkl$|possession_summary\.csv$|tactic_suggestions\.csv$"
                            r"|train_sequences\.npz$|(^|/)data_extracted/|NBA-Player-Movements-master/|\.7z$"
                            r"|(^|/)data/(real|external)/"),
    ("consent_or_personal", r"(?i)consent|phieu_dong_y|dong_y|đồng_ý"),
    ("local_only", r"(^|/)(\.venv|venv|__pycache__|\.pytest_cache|demo_test|_to_delete|node_modules)/"
                   r"|(^|/)smartcoach-model(/|$)|(^|/)KIEM_KE_GITHUB\.md$|\.pyc$"),
]
PATH_RULES = [(n, re.compile(p)) for n, p in PATH_RULES]

KEY_PATTERNS = [
    ("key_anthropic", re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}")),
    ("key_openai", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{20,}")),
    ("key_google_AIza", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("key_google_AQ", re.compile(r"\bAQ\.[A-Za-z0-9_\-.]{10,}")),
    ("key_github", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}")),
    ("key_hf", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("key_assign", re.compile(r"(?i)\b[A-Z_]*(?:API_?KEY|TOKEN|PASSWORD|PASSWD|SECRET)\s*[=:]\s*[\"']([^\"'\s]{6,})[\"']")),
    ("key_env_assign", re.compile(r"\b(?:OPENAI|GEMINI|GOOGLE|ANTHROPIC|HF|HUGGINGFACE)_[A-Z_]*(?:KEY|TOKEN)\s*=\s*([^\s\"']{12,})")),
]
EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
EMAIL_OK = {"noreply@anthropic.com", "noreply@github.com"}
PERSONAL_PATH = re.compile(r"(?i)[A-Z]:\\{1,2}Users\\{1,2}[^\\\s\"']+|/Users/[A-Za-z][^/\s\"']*|/home/[a-z][^/\s\"']*")
LABEL_HEADER = re.compile(r"(?i)(^|[,|\t\s\"])(final_label|human_label|label_a|label_b)([,|\t\s\"]|$)")
POSSESSION_ID = re.compile(r"\b\d{10}_\d{4}\b")
CLASS_WORD = re.compile(r"\b(pick_and_roll|isolation|motion_offense|fast_break|unclear)\b")
TEXT_SUFFIXES = {".py", ".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".toml", ".ipynb", ".cfg", ".ini",
                 ".gitignore", ".gitattributes", ".html", ".tex", ".bib", ".sh", ".ps1", ""}


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def index_files(repo: Path) -> list[str]:
    out = git(repo, "ls-files", "-z", "--cached")
    return sorted({p for p in out.decode("utf-8").split("\0") if p})


def read_index_blob(repo: Path, path: str) -> bytes:
    return git(repo, "cat-file", "blob", f":{path}")


def load_blind_ids(repo: Path, explicit: str | None) -> set[str]:
    cands = [Path(explicit)] if explicit else [
        repo / "smartcoach-model/data/annotations/blind_key/blind_key_v1.csv",
        repo / "data/annotations/blind_key/blind_key_v1.csv",
        repo.parent / "smartcoach-model/data/annotations/blind_key/blind_key_v1.csv",
    ]
    for c in cands:
        if c.is_file():
            ids = set()
            with c.open(encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    for k in ("blind_id", "possession_id", "pipe_id"):
                        if row.get(k):
                            ids.add(row[k].strip())
            return ids
    return set()


def load_lines(p: Path) -> list[str]:
    if not p.is_file():
        return []
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def strip_notebook(raw: str, outputs_only: bool) -> str:
    """Notebook text without embedded images; outputs only if asked."""
    nb = json.loads(raw)
    parts = []
    for cell in nb.get("cells", []):
        if not outputs_only:
            parts.append("".join(cell.get("source", [])))
        for out in cell.get("outputs", []) or []:
            if "text" in out:
                parts.append("".join(out["text"]))
            for mime, val in (out.get("data") or {}).items():
                if mime.startswith("text/") or mime == "application/json":
                    parts.append(val if isinstance(val, str) else "".join(val) if isinstance(val, list) else json.dumps(val))
            if "traceback" in out:
                parts.append("\n".join(out["traceback"]))
    return "\n".join(parts)


def content_findings(text: str, blind: set[str], names: list[str], notebook_outputs: bool,
                     label_table: bool = True) -> list[tuple[str, str]]:
    found = []
    for name, pat in KEY_PATTERNS:
        for m in pat.finditer(text):
            found.append((name, (m.group(1) if m.groups() else m.group(0))[:4]))
    for m in EMAIL.finditer(text):
        if m.group(0).lower() not in EMAIL_OK:
            found.append(("email", m.group(0)[:4]))
    for m in PERSONAL_PATH.finditer(text):
        found.append(("personal_path", m.group(0)[:4]))
    for b in blind:
        if re.search(r"(?<![A-Za-z0-9+/_])" + re.escape(b) + r"(?![A-Za-z0-9+/_])", text):
            found.append(("blind_pack_id", b[:4]))
    for n in names:
        if re.search(r"(?i)\b" + re.escape(n) + r"\b", text):
            found.append(("personal_name", n[:4]))
    for line in (text.splitlines() if label_table else []):
        if LABEL_HEADER.search(line) and (POSSESSION_ID.search(line) or re.search(r"(?i)possession_id|stage1_id|pipe_id|\bid\b", line)):
            found.append(("human_label_table", line.strip()[:4]))
            break
    if notebook_outputs:
        if re.search(r"(?i)\bfinal_label\b", text):
            found.append(("notebook_output_final_label", "fina"))
        for line in text.splitlines():
            if POSSESSION_ID.search(line) and CLASS_WORD.search(line):
                found.append(("notebook_output_id_with_class", line.strip()[:4]))
                break
    # de-duplicate, keep order
    seen, uniq = set(), []
    for f in found:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    return uniq


def allowed(allow: list[str], path: str, rule: str) -> bool:
    for ln in allow:
        parts = ln.split("\t")
        if len(parts) >= 2 and parts[0] == path and parts[1] in (rule, "*"):
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".", help="repository root (default: current directory)")
    ap.add_argument("--blind-key", default=None, help="path to blind_key_v1.csv (optional)")
    ap.add_argument("--notebook-outputs", nargs="*", default=None,
                    help="scan only the outputs of these notebook files (working tree), not the git index")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    blind = load_blind_ids(repo, args.blind_key)
    names = load_lines(repo / ".sensitive_names")
    allow = load_lines(repo / ".sensitive_allowlist")
    findings: list[tuple[str, str, str]] = []

    if args.notebook_outputs is not None:
        for nbp in args.notebook_outputs:
            raw = Path(nbp).read_text(encoding="utf-8")
            text = strip_notebook(raw, outputs_only=True)
            for rule, pre in content_findings(text, blind, names, notebook_outputs=True):
                findings.append((nbp, rule, pre))
        scanned = len(args.notebook_outputs)
    else:
        files = index_files(repo)
        scanned = len(files)
        for path in files:
            for rule, pat in PATH_RULES:
                if pat.search(path) and not allowed(allow, path, rule):
                    findings.append((path, rule, ""))
            data = read_index_blob(repo, path)
            if len(data) > MAX_BYTES and not allowed(allow, path, "size"):
                findings.append((path, "size_over_50MB", f"{len(data) / 2**20:.0f}MB"))
            suffix = Path(path).suffix.lower()
            if suffix not in TEXT_SUFFIXES or b"\x00" in data[:8192]:
                continue
            text = data.decode("utf-8", "ignore")
            chunks = [(text, False, True)]
            if suffix == ".ipynb":
                try:
                    nb = json.loads(text)
                    source = "\n".join("".join(c.get("source", [])) for c in nb.get("cells", []))
                    # code may name label columns; only outputs are checked for label tables
                    chunks = [(source, False, False), (strip_notebook(text, outputs_only=True), True, True)]
                except json.JSONDecodeError:
                    pass
            for chunk, nb_out, table in chunks:
                for rule, pre in content_findings(chunk, blind, names, notebook_outputs=nb_out, label_table=table):
                    if not allowed(allow, path, rule) and (path, rule, pre) not in findings:
                        findings.append((path, rule, pre))

    print(f"check_no_sensitive: scanned {scanned} file(s); blind ids loaded: {len(blind)}; "
          f"names loaded: {len(names)}; allowlist rows: {len(allow)}")
    for path, rule, pre in findings:
        print(f"FAIL\t{path}\t{rule}\t{pre + '…' if pre else ''}")
    print("RESULT:", "FAIL" if findings else "PASS", f"({len(findings)} finding(s))")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
