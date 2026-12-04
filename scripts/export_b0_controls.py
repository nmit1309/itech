"""
Copy the chance baseline and the shuffled-label control of the B0 retrain (runs/weak_baselines_35b_B0, gitignored)
into a committed source, reports/3.5b-B0/controls.json, so that the numbers registry can point at it.

READ ONLY: reads the saved results.jsonl and each control run's saved test metrics (no model is fitted, no test set
is read again). WEAK-LABEL ONLY: macro-F1 on the weak-label test split, not tactic recognition accuracy.
Each per-seed value is checked against the run's own test_metrics.json; the script stops on any difference.

    python scripts/export_b0_controls.py
"""

from __future__ import annotations

import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smartcoach.training import weak_baselines as wb  # noqa: E402

RUN = ROOT / "runs/weak_baselines_35b_B0"
OUT = ROOT / "reports/3.5b-B0/controls.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    rows = [json.loads(ln) for ln in (RUN / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")]  # line 1 is a "#" banner (run_weak_baselines.py)
    out = {"banner": "WEAK-LABEL ONLY: macro-F1 on the weak-label test split (B0 retrain), not tactic recognition accuracy",
           "source": "runs/weak_baselines_35b_B0/results.jsonl", "source_sha256": sha256(RUN / "results.jsonl"),
           "run_git_commit": (RUN / "git_commit.txt").read_text(encoding="utf-8").strip(),
           "script": "scripts/export_b0_controls.py", "modes": {}}
    for mode in ("C4", "C5"):
        ch = [r for r in rows if r.get("kind") == "chance" and r.get("mode") == mode]
        ctl = sorted((r for r in rows if r.get("kind") == "control" and r.get("mode") == mode), key=lambda r: r["seed"])
        if len(ch) != 1 or len(ctl) != 3:
            raise SystemExit(f"STOP: {mode}: expected 1 chance row and 3 control rows, got {len(ch)} / {len(ctl)}")
        seeds = {}
        for r in ctl:
            run_dir = ROOT / Path(r["run_dir"].replace("\\", "/"))
            saved = json.loads((run_dir / wb.TEST_METRICS_FILE).read_text(encoding="utf-8"))["macro_f1"]
            if abs(saved - r["test_macro_f1"]) > 1e-12:
                raise SystemExit(f"STOP: {run_dir.name}: results.jsonl {r['test_macro_f1']} != test_metrics {saved}")
            if (run_dir / "git_commit.txt").read_text(encoding="utf-8").strip() != out["run_git_commit"]:
                raise SystemExit(f"STOP: {run_dir.name} was not run from {out['run_git_commit']}")
            seeds[str(r["seed"])] = r["test_macro_f1"]
        v = list(seeds.values())
        out["modes"][mode] = {
            "chance": {k: ch[0][f"test_{k}"] for k in ("chance", "uniform", "stratified", "majority")},
            "chance_rule": "max of uniform / stratified (class prior) / majority, mean over n_draws random predictions "
                           "(configs/weak_baseline.yaml chance)",
            "shuffled_label_control": {"model": ctl[0]["model"], "features": ctl[0]["features"], "per_seed": seeds,
                                       "mean": st.mean(v), "sd_ddof1": st.stdev(v)},
        }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["modes"]["C5"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
