"""
Phase 3.5a job queue for the sequence models (lstm raw / time-normalized x seeds).

WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.

This module holds the parts that do not train: job list, run-directory state, the time-based plan
(epochs, hidden size) and the queue loop. The training itself is a callable passed in by
scripts/run_stage35a_queue.py, so the queue rules can be tested with a fake runner.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

# Run-directory states
ABSENT = "absent"
DONE = "done"
PARTIAL_CHECKPOINT = "partial_checkpoint"
PARTIAL_EMPTY = "partial_no_checkpoint"
TEST_TOUCHED = "test_touched_not_saved"

TEST_METRICS_FILE = "test_metrics.json"
LAST_CHECKPOINT = "last.pt"
CONFUSION_FILE = "confusion_matrix.csv"
HISTORY_FILE = "metrics_history.csv"
TEST_MARKER = "TEST_STARTED"        # written right before the test split is read, removed after it is saved
EPOCH_TIMES_FILE = "epoch_times.csv"
RESULT_ROW_FILE = "result_row.json"

PROGRESS_COLUMNS = [
    "job_id", "mode", "model", "variant", "seed", "hidden", "epochs_cap", "status", "epochs_done",
    "best_epoch", "best_val_macro_f1_shuffled", "test_macro_f1", "seconds", "run_dir", "updated",
]


class QueueStopped(RuntimeError):
    """The queue must stop and wait for a person (e.g. the test split was read but not saved)."""


@dataclass(frozen=True)
class Job:
    mode: str
    model: str
    variant: str
    seed: int
    hidden: int
    epochs: int

    @property
    def job_id(self) -> str:
        return f"{self.mode}_{self.model}_{self.variant}_h{self.hidden}_e{self.epochs}_s{self.seed}"


# ---------------------------------------------------------------- state of a run directory

def _valid_test_metrics(path: Path) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            return "macro_f1" in json.load(f)
    except (OSError, ValueError):
        return False


def job_state(run_dir: Path) -> str:
    """
    State of one run directory, read from disk only.

    TEST_TOUCHED: the test split may have been read but its result is not saved (marker left by an
    interrupted test, a confusion matrix without test_metrics.json, a temp or unreadable
    test_metrics.json). Such a job is never rerun or resumed automatically.
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return ABSENT
    test_path = run_dir / TEST_METRICS_FILE
    if test_path.exists():
        return DONE if _valid_test_metrics(test_path) else TEST_TOUCHED
    signs = (TEST_MARKER, CONFUSION_FILE, TEST_METRICS_FILE + ".tmp")
    if any((run_dir / s).exists() for s in signs):
        return TEST_TOUCHED
    if (run_dir / LAST_CHECKPOINT).exists():
        return PARTIAL_CHECKPOINT
    return PARTIAL_EMPTY


# ---------------------------------------------------------------- plan chosen from time only

def plan_from_timing(timing: Dict[str, Any], qcfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Per variant: the first hidden size in qcfg["hidden_candidates"] that fits at least epochs_min
    epochs in the job budget, and the number of epochs (capped at epochs_max).

    Uses only measured seconds (data load, one train epoch, one val pass); no metric is read.
    epochs = floor(safety * (budget - load - test pass) / seconds per epoch), test pass ~ val pass.
    """
    budget, safety = float(qcfg["budget_seconds"]), float(qcfg["safety"])
    plan: Dict[str, Dict[str, Any]] = {}
    for variant in qcfg["variants"]:
        entry = timing["variants"][variant]
        load = float(timing["load_seconds"]) + float(entry.get("dataset_seconds", 0.0))
        chosen = None
        for hidden in qcfg["hidden_candidates"]:
            t = entry["hidden"][str(hidden)]
            epoch_s = float(t["train_epoch_seconds"]) + float(t["val_seconds"])
            room = safety * (budget - load - float(t["val_seconds"]))
            fits = int(math.floor(room / epoch_s)) if room > 0 else 0
            if fits >= int(qcfg["epochs_min"]):
                chosen = {"hidden": int(hidden), "epochs": min(fits, int(qcfg["epochs_max"])),
                          "epoch_seconds": round(epoch_s, 2), "epochs_fitting_budget": fits}
                break
        if chosen is None:
            raise QueueStopped(
                f"No hidden size in {qcfg['hidden_candidates']} fits {qcfg['epochs_min']} epochs of "
                f"variant {variant} in {budget:.0f} s; a person must change budget_seconds or hidden_candidates."
            )
        plan[variant] = chosen
    return plan


def load_or_freeze_plan(plan_path: Path, timing_path: Path, qcfg: Dict[str, Any]) -> Dict[str, Any]:
    """The plan is computed once from the timing file, then frozen so a later timing cannot change running jobs."""
    plan_path, timing_path = Path(plan_path), Path(timing_path)
    if plan_path.exists():
        with open(plan_path, encoding="utf-8") as f:
            return json.load(f)
    if qcfg.get("fixed_plan"):
        return freeze_fixed_plan(plan_path, qcfg)
    if not timing_path.exists():
        raise QueueStopped(f"No timing file {timing_path}; run the script with --measure first.")
    with open(timing_path, encoding="utf-8") as f:
        timing = json.load(f)
    plan = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "rule": "time only: first hidden in hidden_candidates fitting epochs_min epochs in budget_seconds",
        "budget_seconds": qcfg["budget_seconds"], "timing_threads": timing.get("threads"),
        "variants": plan_from_timing(timing, qcfg),
    }
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(plan_path, plan)
    return plan


def freeze_fixed_plan(plan_path: Path, qcfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    A plan declared in the config (qcfg["fixed_plan"]: variant -> hidden, epochs), not from timing.
    Written once to plan_path, then frozen like a timed plan: a later config edit does not change it.
    Used by the 3.5b convergence queue (epochs is a cap; early stopping ends the run).
    """
    fixed = qcfg["fixed_plan"]
    missing = [v for v in qcfg["variants"] if v not in fixed]
    if missing:
        raise QueueStopped(f"fixed_plan has no entry for variants {missing}")
    plan = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "rule": "fixed in config (not from timing): " + str(qcfg.get("reason", "")).strip(),
        "budget_seconds": qcfg.get("budget_seconds"),
        "variants": {v: {"hidden": int(fixed[v]["hidden"]), "epochs": int(fixed[v]["epochs"])}
                     for v in qcfg["variants"]},
    }
    Path(plan_path).parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(plan_path), plan)
    return plan


def freeze_addenda(plan_path: Path, plan: Dict[str, Any], qcfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Jobs added after the plan was frozen (qcfg["addenda"]), recorded in plan["addenda"] once and never changed.

    Each addendum names a variant and the variant whose frozen hidden/epochs it copies (match_plan_of),
    e.g. resample32 with the epochs of raw. Optional epochs_from / hidden_from take only the epochs / hidden
    from another frozen variant (e.g. raw hidden with the epochs of resample32). plan["variants"] (the original
    plan) is never modified; an addendum already in the plan keeps its recorded hidden/epochs even if the
    config changes later.
    """
    recorded = {a["name"]: a for a in plan.get("addenda", [])}
    changed = False
    for spec in qcfg.get("addenda") or []:
        if spec["name"] in recorded:
            continue
        hidden_from = spec.get("hidden_from", spec["match_plan_of"])
        epochs_from = spec.get("epochs_from", spec["match_plan_of"])
        entry = {"name": spec["name"], "variant": spec["variant"], "match_plan_of": spec["match_plan_of"],
                 "hidden": int(plan["variants"][hidden_from]["hidden"]),
                 "epochs": int(plan["variants"][epochs_from]["epochs"])}
        if hidden_from != spec["match_plan_of"] or epochs_from != spec["match_plan_of"]:
            entry.update({"hidden_from": hidden_from, "epochs_from": epochs_from})
        entry.update({"reason": spec.get("reason", ""), "added": datetime.now().isoformat(timespec="seconds")})
        plan.setdefault("addenda", []).append(entry)
        recorded[spec["name"]] = entry
        changed = True
    if changed:
        write_json_atomic(Path(plan_path), plan)
    return plan


def build_jobs(qcfg: Dict[str, Any], plan: Dict[str, Any], mode: str, seeds: Sequence[int]) -> List[Job]:
    """Original plan jobs first (unchanged order and ids), then jobs from plan["addenda"]."""
    jobs = []
    for model in qcfg["models"]:
        for variant in qcfg["variants"]:
            p = plan["variants"][variant]
            jobs += [Job(mode, model, variant, int(s), int(p["hidden"]), int(p["epochs"])) for s in seeds]
    seen = {j.job_id for j in jobs}
    for model in qcfg["models"]:
        for a in plan.get("addenda", []):
            for s in seeds:
                job = Job(mode, model, a["variant"], int(s), int(a["hidden"]), int(a["epochs"]))
                if job.job_id not in seen:
                    jobs.append(job)
                    seen.add(job.job_id)
    return jobs


# ---------------------------------------------------------------- small file helpers

def write_json_atomic(path: Path, payload: Any) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def epoch_seed(seed: int, completed_epochs: int) -> int:
    """Seed of the train-loader shuffle for the next epoch; depends only on (seed, epoch), so resume is exact."""
    return int(seed) * 10_007 + int(completed_epochs)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def run_summary(run_dir: Path) -> Dict[str, Any]:
    """Numbers for the progress file, read from disk (history, epoch times, test metrics)."""
    run_dir = Path(run_dir)
    hist = _read_csv_rows(run_dir / HISTORY_FILE)
    out: Dict[str, Any] = {"epochs_done": len(hist), "best_epoch": "", "best_val_macro_f1_shuffled": "",
                           "test_macro_f1": "", "seconds": ""}
    if hist:
        best = max(hist, key=lambda r: float(r["val_macro_f1_shuffled"]))
        out["best_epoch"], out["best_val_macro_f1_shuffled"] = best["epoch"], round(float(best["val_macro_f1_shuffled"]), 4)
    times = _read_csv_rows(run_dir / EPOCH_TIMES_FILE)
    if times:
        out["seconds"] = round(sum(float(r["seconds"]) for r in times), 1)
    if job_state(run_dir) == DONE:
        with open(run_dir / TEST_METRICS_FILE, encoding="utf-8") as f:
            out["test_macro_f1"] = round(json.load(f)["macro_f1"], 4)
    return out


def write_progress(path: Path, jobs: Sequence[Job], runs_dir: Path, status_override: Optional[Dict[str, str]] = None) -> None:
    """Rewrite the whole progress CSV from disk; status_override marks the job in flight (e.g. interrupted)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write("# WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật\n")
        w = csv.DictWriter(f, fieldnames=PROGRESS_COLUMNS)
        w.writeheader()
        for job in jobs:
            run_dir = Path(runs_dir) / job.job_id
            status = (status_override or {}).get(job.job_id, job_state(run_dir))
            w.writerow({"job_id": job.job_id, "mode": job.mode, "model": job.model, "variant": job.variant,
                        "seed": job.seed, "hidden": job.hidden, "epochs_cap": job.epochs, "status": status,
                        **run_summary(run_dir), "run_dir": str(run_dir), "updated": now})
    os.replace(tmp, path)


# ---------------------------------------------------------------- queue loop

RunJob = Callable[[Job, Path, bool], Any]


def run_queue(jobs: Sequence[Job], runs_dir: Path, progress_path: Path, run_job: RunJob, max_jobs: int = 1,
              cooldown_seconds: float = 60.0, sleep: Callable[[float], None] = time.sleep,
              log: Callable[[str], None] = print) -> List[str]:
    """
    Run at most max_jobs unfinished jobs in order; returns the job ids that were run.

    - done (valid test_metrics.json): skipped, never trained or tested again;
    - partial with last.pt: resumed (run_job(..., resume=True));
    - partial without checkpoint: its directory is deleted (name logged), then the job starts over;
    - test touched but not saved: nothing runs; QueueStopped is raised so a person decides.
    progress_path is rewritten after every job and when the queue is interrupted.
    """
    runs_dir = Path(runs_dir)
    states = {j.job_id: job_state(runs_dir / j.job_id) for j in jobs}
    write_progress(progress_path, jobs, runs_dir)
    touched = [jid for jid, s in states.items() if s == TEST_TOUCHED]
    if touched:
        raise QueueStopped(
            "Test split may have been read without a saved result for: " + ", ".join(touched)
            + ". Nothing was run. Ask the person in charge before touching these directories."
        )
    for jid, s in states.items():
        log(f"  {jid}: {s}")
    todo = [j for j in jobs if states[j.job_id] != DONE]
    if not todo:
        log("All jobs done; nothing to run.")
        return []
    ran: List[str] = []
    for i, job in enumerate(todo[:max(0, int(max_jobs))]):
        run_dir = runs_dir / job.job_id
        state = job_state(run_dir)  # re-read: a previous job in this loop cannot change it, but disk is the truth
        if state == TEST_TOUCHED:
            raise QueueStopped(f"Test split may have been read without a saved result: {run_dir}")
        if state == PARTIAL_EMPTY:
            log(f"Deleting unfinished run without checkpoint: {run_dir}")
            shutil.rmtree(run_dir)
        resume = state == PARTIAL_CHECKPOINT
        log(f"[{i + 1}/{min(len(todo), max_jobs)}] {job.job_id} ({'resume' if resume else 'new'})")
        try:
            run_job(job, run_dir, resume)
        except KeyboardInterrupt:
            write_progress(progress_path, jobs, runs_dir,
                           {job.job_id: "interrupted" if job_state(run_dir) != TEST_TOUCHED else TEST_TOUCHED})
            raise
        ran.append(job.job_id)
        write_progress(progress_path, jobs, runs_dir)
        if i + 1 < min(len(todo), max_jobs) and cooldown_seconds > 0:
            log(f"Cooldown {cooldown_seconds:.0f} s")
            sleep(cooldown_seconds)
    left = len(todo) - len(ran)
    log(f"Ran {len(ran)} job(s); {left} left.")
    return ran
