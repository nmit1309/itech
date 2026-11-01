"""Select and extract SportVU games from the read-only parent archive folder.

Selection uses file names only (date, away, home), never labels or model output.
Stops early when the configured size or time limit is exceeded.
"""

import argparse
import csv
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import py7zr

from smartcoach.config import load_config

ROOT = Path(__file__).resolve().parents[1]
NAME_PATTERN = re.compile(r"(\d\d)\.(\d\d)\.(\d{4})\.(\w+)\.at\.(\w+)\.7z$")


def parse_archive_name(name: str) -> dict | None:
    """Return date, teams and month for an archive name, or None when it does not match."""
    match = NAME_PATTERN.search(name)
    if match is None:
        return None
    month, day, year, away, home = match.groups()
    return {"date": f"{year}-{month}-{day}", "month": f"{year}-{month}", "away": away, "home": home}


def select_games(archives: list[dict], n_games: int) -> list[dict]:
    """
    Greedily pick games covering the most teams and months.
    Each step prefers new teams, then new months, then the least used teams and
    months; ties resolve by file name, so the result is deterministic.
    Returns every archive in pick order, so the caller can skip broken ones.
    """
    remaining = sorted(archives, key=lambda a: a["file"])
    team_use: Counter = Counter()
    month_use: Counter = Counter()
    ordered = []
    while remaining:
        def rank(a):
            teams = (a["away"], a["home"])
            return (
                -sum(team_use[t] == 0 for t in teams),
                month_use[a["month"]] > 0,
                sum(team_use[t] for t in teams),
                month_use[a["month"]],
                a["file"],
            )
        best = min(remaining, key=rank)
        remaining.remove(best)
        ordered.append(best)
        if len(ordered) <= n_games:
            team_use.update((best["away"], best["home"]))
            month_use[best["month"]] += 1
    return ordered


def extract_one(archive: Path, out_dir: Path) -> tuple[Path, int]:
    """Extract the single JSON of an archive into out_dir, return its path and size."""
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        with py7zr.SevenZipFile(archive, "r") as z:
            names = z.getnames()
            members = [n for n in names if n.lower().endswith(".json")]
            if len(members) != 1:
                raise ValueError(f"expected one JSON, found {names}")
            z.extract(path=tmp, targets=members)
        source = Path(tmp) / members[0]
        target = out_dir / Path(members[0]).name
        shutil.move(str(source), target)
    return target, target.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "possession.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)["extraction"]

    archive_dir = (ROOT / cfg["archive_dir"]).resolve()
    out_dir = ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    archives, excluded = [], []
    for path in sorted(archive_dir.glob("*.7z")):
        parsed = parse_archive_name(path.name)
        if path.stat().st_size < cfg["min_archive_mb"] * 1024 * 1024:
            excluded.append((path.name, path.stat().st_size))
        elif parsed is None:
            excluded.append((path.name, "unparsed name"))
        else:
            archives.append({"file": path.name, "size": path.stat().st_size, **parsed})
    print(f"archives: {len(archives)} usable, excluded: {excluded}")

    rows, failures, total_bytes = [], [], 0
    started = time.perf_counter()
    for archive in select_games(archives, cfg["n_games"]):
        if len(rows) == cfg["n_games"]:
            break
        t0 = time.perf_counter()
        try:
            json_path, size = extract_one(archive_dir / archive["file"], out_dir)
        except Exception as error:  # a corrupt archive is replaced by the next pick
            failures.append((archive["file"], repr(error)))
            print(f"FAILED {archive['file']}: {error!r}")
            continue
        seconds = time.perf_counter() - t0
        total_bytes += size
        rows.append({
            **{k: archive[k] for k in ("file", "date", "month", "away", "home")},
            "archive_mb": round(archive["size"] / 1e6, 1),
            "json_file": json_path.name,
            "json_mb": round(size / 1e6, 1),
            "extract_s": round(seconds, 1),
        })
        print(f"{len(rows):2d} {archive['file']} -> {json_path.name} {size / 1e6:.1f} MB {seconds:.1f} s", flush=True)
        if total_bytes > cfg["max_total_gb"] * 1e9:
            print(f"STOP: {total_bytes / 1e9:.2f} GB exceeds {cfg['max_total_gb']} GB")
            break
        if time.perf_counter() - started > cfg["max_total_hours"] * 3600:
            print(f"STOP: exceeds {cfg['max_total_hours']} hours")
            break

    manifest = ROOT / cfg["manifest"]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    teams = Counter(t for r in rows for t in (r["away"], r["home"]))
    months = Counter(r["month"] for r in rows)
    print(f"games: {len(rows)}; failures: {failures}")
    print(f"teams covered: {len(teams)}; games per team min {min(teams.values())} max {max(teams.values())}")
    print(f"months: {dict(sorted(months.items()))}")
    print(f"total: {total_bytes / 1e9:.2f} GB in {(time.perf_counter() - started) / 60:.1f} min; "
          f"mean {sum(r['extract_s'] for r in rows) / len(rows):.1f} s/game")
    return 0 if len(rows) == cfg["n_games"] else 1


if __name__ == "__main__":
    sys.exit(main())
