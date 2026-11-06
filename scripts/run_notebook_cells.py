"""Run the code cells of a notebook COPY in one namespace, without Jupyter.

Used for Phase 3.4d because the venv has no nbconvert/papermill/ipykernel.
Reads the .ipynb with json, applies literal text replacements (logged), skips
listed cells, strips IPython magics, and records per-cell status, time, peak
RSS and a short traceback. It never writes the notebook back.

Usage:
  python scripts/run_notebook_cells.py --nb <copy.ipynb> --workdir <dir> --log <log.json>
      [--replace OLD=>NEW ...] [--skip 13,19]
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

import psutil


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def _peak_rss(stop: threading.Event, box: dict) -> None:
    proc = psutil.Process()
    while not stop.is_set():
        box["peak"] = max(box["peak"], proc.memory_info().rss)
        time.sleep(0.2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", required=True, type=Path)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--replace", nargs="*", default=[], help="OLD=>NEW literal replacements")
    ap.add_argument("--skip", default="", help="comma-separated cell indices to skip")
    args = ap.parse_args()
    args.nb, args.workdir, args.log = args.nb.resolve(), args.workdir.resolve(), args.log.resolve()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.show = lambda *a, **k: None

    nb = json.loads(args.nb.read_text(encoding="utf-8"))
    skip = {int(s) for s in args.skip.split(",") if s.strip()}
    repl = [r.split("=>", 1) for r in args.replace]
    args.workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(args.workdir)

    def display(*objs, **_):
        for o in objs:
            print(o)

    ns: dict = {"__name__": "__main__", "display": display}
    log: dict = {"notebook": str(args.nb), "python": sys.version, "cells": [], "replacements": []}
    out_txt = open(args.log.with_suffix(".stdout.txt"), "w", encoding="utf-8")
    t_all = time.perf_counter()
    rss = {"peak": psutil.Process().memory_info().rss}
    stop = threading.Event()
    th = threading.Thread(target=_peak_rss, args=(stop, rss), daemon=True)
    th.start()

    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        rec: dict = {"cell": i}
        if not src.strip():
            rec["status"] = "empty"
            log["cells"].append(rec)
            continue
        if i in skip:
            rec["status"] = "skipped"
            log["cells"].append(rec)
            out_txt.write(f"\n######## CELL {i} SKIPPED\n")
            continue
        for old, new in repl:
            n = src.count(old)
            if n:
                src = src.replace(old, new)
                log["replacements"].append({"cell": i, "old": old, "new": new, "count": n})
        magics = [ln for ln in src.splitlines() if ln.lstrip().startswith(("%", "!"))]
        if magics:
            rec["stripped_magics"] = magics
            src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!")))
        out_txt.write(f"\n######## CELL {i}\n")
        buf = io.StringIO()
        rss_before = rss["peak"]
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(_Tee(buf, out_txt)):
                exec(compile(src, f"<cell {i}>", "exec"), ns)
            rec["status"] = "ok"
        except BaseException as e:  # noqa: BLE001 - record and continue
            tb = traceback.format_exception(type(e), e, e.__traceback__)
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback_tail"] = "".join(tb[-3:])
            out_txt.write("ERROR: " + rec["error"] + "\n")
        plt.close("all")
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        rec["peak_rss_mb_so_far"] = round(max(rss["peak"], rss_before) / 2**20, 1)
        rec["stdout_chars"] = len(buf.getvalue())
        log["cells"].append(rec)
        out_txt.flush()
        print(f"cell {i}: {rec['status']} {rec['seconds']}s {rec.get('error', '')}", file=sys.__stderr__)

    stop.set()
    th.join()
    log["total_seconds"] = round(time.perf_counter() - t_all, 1)
    log["peak_rss_mb"] = round(rss["peak"] / 2**20, 1)
    out_txt.close()
    args.log.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
