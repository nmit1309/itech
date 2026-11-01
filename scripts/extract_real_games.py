"""Select and extract SportVU games from the read-only parent archive folder.

Selection uses file names only (date, away, home), never labels or model output.
Games already in the manifest are kept, except those in exclude_games. A new game whose
shot clock is mostly null is rejected and replaced by the next pick.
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

import numpy as np
import py7zr

from smartcoach.config import load_config
from smartcoach.data.sportvu import parse_game

ROOT = Path(__file__).resolve().parents[1]
NAME_PATTERN = re.compile(r"(\d\d)\.(\d\d)\.(\d{4})\.(\w+)\.at\.(\w+)\.7z$")
MANIFEST_FIELDS = ["file", "date", "month", "away", "home", "archive_mb", "json_file", "json_mb", "extract_s"]
REJECTED_FIELDS = ["file", "json_file", "reason", "shot_clock_null_ratio"]


def parse_archive_name(name: str) -> dict | None:
    """Return date, teams and month for an archive name, or None when it does not match."""
    match = NAME_PATTERN.search(name)
    if match is None:
        return None
    month, day, year, away, home = match.groups()
    return {"date": f"{year}-{month}-{day}", "month": f"{year}-{month}", "away": away, "home": home}


def next_game(remaining: list[dict], team_use: Counter, month_use: Counter) -> dict:
    """Prefer new teams, then new months, then the least used teams and months; ties by file name."""
    def rank(a):
        teams = (a["away"], a["home"])
        return (
            -sum(team_use[t] == 0 for t in teams),
            month_use[a["month"]] > 0,
            sum(team_use[t] for t in teams),
            month_use[a["month"]],
            a["file"],
        )
    return min(remaining, key=rank)


def usage_counts(games: list[dict]) -> tuple[Counter, Counter]:
    """How often each team and month already appears in games."""
    return Counter(t for g in games for t in (g["away"], g["home"])), Counter(g["month"] for g in games)


def select_games(archives: list[dict], n_games: int, kept: list[dict] = ()) -> list[dict]:
    """
    Greedily pick games covering the most teams and months, on top of the games in kept,
    so teams short of games come first. The result is deterministic.
    Returns every archive in pick order, so the caller can skip broken ones.
    """
    remaining = sorted(archives, key=lambda a: a["file"])
    team_use, month_use = usage_counts(list(kept))
    ordered = []
    while remaining:
        best = next_game(remaining, team_use, month_use)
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


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)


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

    manifest = ROOT / cfg["manifest"]
    rejected_path = ROOT / cfg["rejected_manifest"]
    previous = read_csv(manifest)
    rejected = read_csv(rejected_path)
    excluded_games = set(cfg["exclude_games"])
    for row in previous:
        if Path(row["json_file"]).stem in excluded_games:
            rejected.append({"file": row["file"], "json_file": row["json_file"], "reason": "exclude_games"})
    rows = [r for r in previous if Path(r["json_file"]).stem not in excluded_games]
    print(f"kept from manifest: {len(rows)}; rejected so far: {[r['file'] for r in rejected]}")

    taken = {r["file"] for r in rows} | {r["file"] for r in rejected}
    remaining = sorted((a for a in archives if a["file"] not in taken), key=lambda a: a["file"])
    team_use, month_use = usage_counts(rows)
    print(f"teams with fewest games before adding: {sorted(team_use.items(), key=lambda kv: kv[1])[:6]}")

    failures, stopped = [], None
    total_bytes = sum((out_dir / r["json_file"]).stat().st_size for r in rows)
    started = time.perf_counter()
    while remaining and len(rows) < cfg["n_games"]:
        if total_bytes > cfg["max_total_gb"] * 1e9:
            stopped = f"{total_bytes / 1e9:.2f} GB exceeds {cfg['max_total_gb']} GB"
            break
        if time.perf_counter() - started > cfg["max_total_minutes"] * 60:
            stopped = f"exceeds {cfg['max_total_minutes']} minutes"
            break
        archive = next_game(remaining, team_use, month_use)
        remaining.remove(archive)
        t0 = time.perf_counter()
        try:
            json_path, size = extract_one(archive_dir / archive["file"], out_dir)
            null_ratio = float(np.isnan(parse_game(json_path).shot_clock).mean())
        except Exception as error:  # a corrupt archive is replaced by the next pick
            failures.append((archive["file"], repr(error)))
            print(f"FAILED {archive['file']}: {error!r}")
            continue
        seconds = time.perf_counter() - t0
        if json_path.stem in excluded_games or null_ratio > cfg["max_shot_clock_null_ratio"]:
            # Clock metadata only: no possession, label or model output was looked at
            json_path.unlink()
            rejected.append({"file": archive["file"], "json_file": json_path.name,
                             "reason": "shot_clock_null", "shot_clock_null_ratio": round(null_ratio, 4)})
            print(f"REJECTED {archive['file']} -> {json_path.name}: shot clock null {null_ratio:.2%}", flush=True)
            continue
        total_bytes += size
        team_use.update((archive["away"], archive["home"]))
        month_use[archive["month"]] += 1
        rows.append({
            **{k: archive[k] for k in ("file", "date", "month", "away", "home")},
            "archive_mb": round(archive["size"] / 1e6, 1),
            "json_file": json_path.name,
            "json_mb": round(size / 1e6, 1),
            "extract_s": round(seconds, 1),
        })
        print(f"{len(rows):2d} {archive['file']} -> {json_path.name} {size / 1e6:.1f} MB "
              f"null {null_ratio:.2%} {seconds:.1f} s", flush=True)
    if stopped:
        print(f"STOP: {stopped}")

    write_csv(manifest, rows, MANIFEST_FIELDS)
    write_csv(rejected_path, rejected, REJECTED_FIELDS)

    teams = Counter(t for r in rows for t in (r["away"], r["home"]))
    months = Counter(r["month"] for r in rows)
    print(f"games: {len(rows)}; failures: {failures}; rejected: {len(rejected)}")
    print(f"teams covered: {len(teams)}; games per team min {min(teams.values())} max {max(teams.values())}")
    print(f"games per team: {dict(sorted(teams.items()))}")
    print(f"months: {dict(sorted(months.items()))}")
    print(f"total: {total_bytes / 1e9:.2f} GB in the manifest; this run {(time.perf_counter() - started) / 60:.1f} min")
    return 0 if len(rows) == cfg["n_games"] else 1


if __name__ == "__main__":
    sys.exit(main())
