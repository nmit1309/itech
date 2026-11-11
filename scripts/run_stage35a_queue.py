"""
Phase 3.5a queue: lstm on raw trajectories and lstm time-normalized (resample32), 3 seeds each.

WEAK-LABEL ONLY: đo khả năng học lại luật weak 3.4c, KHÔNG phải độ chính xác nhận diện chiến thuật.

Meant to be started by a person in their own terminal (venv active, from smartcoach-model/):
  python scripts/run_stage35a_queue.py --status            # read-only: plan, thread limits, job states
  python scripts/run_stage35a_queue.py --measure           # time 1 train epoch + 1 val pass (no metric used)
  cmd /c start /low /wait python scripts/run_stage35a_queue.py --max-jobs 1

3.5b-prep convergence queue (lstm resample32 h64, cap 40 epochs, patience 5; fixed plan, own output):
  python scripts/run_stage35a_queue.py --queue sequence_queue_35b --status
  cmd /c start /low /wait python scripts/run_stage35a_queue.py --queue sequence_queue_35b --max-jobs 3

Rules (see src/smartcoach/training/stage35a_queue.py): finished jobs and jobs with test_metrics.json
are skipped; partial jobs with last.pt resume; partial jobs without a checkpoint are deleted and
restarted; a job whose test split may have been read without a saved result stops the queue.
Epochs and hidden size come from the measured time per epoch only, never from a metric.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _cpu_limits():
    """Thread limits from configs/train.yaml (cpu section); read before torch is imported."""
    with open(ROOT / "configs" / "train.yaml", encoding="utf-8") as f:
        cpu = (yaml.safe_load(f) or {}).get("cpu") or {}
    return int(cpu.get("num_threads", 3)), int(cpu.get("xgboost_n_jobs", 2))


NUM_THREADS, XGB_N_JOBS = _cpu_limits()
os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)

import torch  # noqa: E402  (after the thread environment variables)

torch.set_num_threads(NUM_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

sys.path.insert(0, str(ROOT / "scripts"))
import run_weak_baselines as rwb  # noqa: E402

from smartcoach.config import load_config  # noqa: E402
from smartcoach.features.sequence import load_feature_config  # noqa: E402
from smartcoach.training import stage35a_queue as q  # noqa: E402
from smartcoach.training import weak_baselines as wb  # noqa: E402
from smartcoach.training.callbacks import load_checkpoint  # noqa: E402

RESUME_FREE_KEYS = {"epochs"}  # the queue steps epochs one at a time; the real cap is epochs_cap


def thread_report() -> str:
    return (f"threads: torch intra-op {torch.get_num_threads()}, inter-op {torch.get_num_interop_threads()}, "
            f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS')}, "
            f"xgboost n_jobs {XGB_N_JOBS} (not used by lstm jobs) [from configs/train.yaml: cpu]")


class Runner:
    """Loads data once per process and trains one job per call."""

    def __init__(self, c, qcfg):
        self.c, self.qcfg, self.sc = c, qcfg, c["sequence"]
        self.train_cfg = load_config(ROOT / "configs" / "train.yaml")
        self.feats = load_feature_config()
        self.mode = c["main_mode"]
        self.class_names = c["modes"][self.mode]
        self.out = ROOT / qcfg["out"]
        self._data = None
        self._ds = {}

    def data(self):
        if self._data is None:
            self._data = rwb.load_data(self.c, need_trajectories=True)
        return self._data

    def datasets(self, variant, include_test=True):
        key = (variant, include_test)
        if key not in self._ds:
            self._ds[key] = rwb.sequence_datasets(self.data(), self.class_names, variant, self.sc["resample_steps"],
                                                  include_test=include_test)
        return self._ds[key]

    def model_config(self, model, hidden):
        return {**load_config(ROOT / "configs" / f"model_{model}.yaml"), "hidden_size": int(hidden)}

    def trainer(self, job, run_dir, include_test=True):
        tr = wb.build_trainer(job.model, self.model_config(job.model, job.hidden), self.feats, self.train_cfg,
                              self.class_names, self.datasets(job.variant, include_test), job.seed, job.epochs,
                              self.sc["patience"], self.sc["batch_size"], run_dir)
        tr.config.update({"variant": job.variant, "epochs_cap": job.epochs, "pkl_sha": self.data()["pkl_sha"],
                          "job_id": job.job_id})
        return tr

    def provenance(self, job, run_dir, resume):
        """
        git_commit.txt, fit_ids.json and run_info.json for the manual-label evaluator (3.5b-prep on).
        With require_clean_git the job only starts (or resumes) from a clean commit, the same one it started from.
        """
        commit = wb.git_state()
        if self.qcfg.get("require_clean_git"):
            try:
                commit = wb.require_clean_tree()
            except RuntimeError as e:
                raise q.QueueStopped(str(e)) from None
            saved = run_dir / wb.GIT_COMMIT_FILE
            if resume and saved.exists() and saved.read_text(encoding="utf-8").strip() != commit:
                raise q.QueueStopped(f"{run_dir} started at commit {saved.read_text(encoding='utf-8').strip()}, "
                                     f"HEAD is now {commit}; not resuming. Ask the person in charge.")
        d = self.data()
        if "ids" not in d:   # tiny datasets in tests carry no possession ids
            return
        if resume and (run_dir / wb.FIT_IDS_FILE).exists():
            return
        rows, _ = rwb.mode_arrays(d, self.class_names)
        wb.write_provenance(run_dir, rwb.fit_ids(d, rows),
                            rwb.run_info(self.c, d, self.mode, self.class_names, model=job.model,
                                         variant=job.variant, hidden=job.hidden, epochs_cap=job.epochs,
                                         patience=self.sc["patience"], resample_steps=self.sc["resample_steps"],
                                         seed=job.seed, job_id=job.job_id), commit)

    def __call__(self, job, run_dir, resume):
        self.provenance(job, run_dir, resume)
        tr = self.trainer(job, run_dir)
        if resume:
            ck = load_checkpoint(run_dir / q.LAST_CHECKPOINT)
            saved, now = ck["config"], tr.config
            diff = [k for k in sorted(saved.keys() | now.keys())
                    if k not in RESUME_FREE_KEYS and saved.get(k) != now.get(k)]
            if diff:
                raise q.QueueStopped(f"{run_dir}: last.pt was made with other settings ({', '.join(diff)}); "
                                     "not resuming. Ask the person in charge.")
            tr.resume(ck)
            print(f"  resumed from last.pt at epoch {tr.epoch}", flush=True)
        times_path = run_dir / q.EPOCH_TIMES_FILE
        if not times_path.exists():
            times_path.write_text("epoch,seconds\n", encoding="utf-8")
        spent = sum(float(r["seconds"]) for r in q._read_csv_rows(times_path))
        while tr.epoch < job.epochs and not tr.early_stopping.should_stop:
            tr.train_loader.generator.manual_seed(q.epoch_seed(job.seed, tr.epoch))
            tr.config["epochs"] = tr.epoch + 1          # one epoch per fit(); last.pt is saved at its end
            t0 = time.perf_counter()
            tr.fit()
            dt = time.perf_counter() - t0
            with open(times_path, "a", encoding="utf-8") as f:
                f.write(f"{tr.epoch},{dt:.3f}\n")
            spent += dt
            r = tr.history[-1]
            eta = dt * (job.epochs - tr.epoch)
            print(f"  {job.job_id} epoch {tr.epoch}/{job.epochs}: train_loss {r['train_loss']:.4f} "
                  f"val_macro_f1_shuffled {r['val_macro_f1_shuffled']:.4f} | {dt:.0f} s, job {spent:.0f} s, "
                  f"ETA <= {eta:.0f} s", flush=True)
        if tr.early_stopping.should_stop:
            print(f"  early stop after epoch {tr.epoch} (patience {self.sc['patience']})", flush=True)

        marker = run_dir / q.TEST_MARKER
        marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
        test = tr.test()  # reads the test split once; writes test_metrics.json atomically
        best = max(tr.history, key=lambda row: row[tr.selection_metric])
        res = {"val": {"macro_f1": best["val_macro_f1"], "accuracy": best["val_acc"]}, "test": test,
               "seconds": spent, "n_params": sum(p.numel() for p in tr.model.parameters()),
               "best_epoch": test["best_epoch"]}
        meta = {"kind": "model", "mode": job.mode, "model": job.model,
                "features": f"perframe54_{job.variant}_h{job.hidden}_e{job.epochs}", "seed": job.seed,
                "hidden": job.hidden, "epochs_cap": job.epochs, "epochs_run": len(tr.history),
                "threads": NUM_THREADS, "job_id": job.job_id, "run_dir": str(run_dir)}
        row = rwb.flat(meta, res, self.class_names)
        q.write_json_atomic(run_dir / q.RESULT_ROW_FILE, row)
        rwb.append_result(self.out, row)
        marker.unlink()
        print(f"  {job.job_id}: done, epochs {len(tr.history)}/{job.epochs}, best {test['best_epoch']}, "
              f"val {best['val_macro_f1']:.4f}, test {test['macro_f1']:.4f}, train {spent:.0f} s "
              f"[{wb.WEAK_ONLY_BANNER}]", flush=True)
        if spent > 1.2 * float(self.qcfg["budget_seconds"]):
            print(f"  WARNING: {job.job_id} took {spent:.0f} s > 1.2 x budget {self.qcfg['budget_seconds']} s", flush=True)


def reconcile_results(jobs, runs_dir, out):
    """A finished job whose row did not reach results.jsonl (crash after the test was saved) gets it now."""
    path = out / rwb.RESULTS
    seen = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                seen.add(json.loads(line).get("job_id"))
    for job in jobs:
        rd = runs_dir / job.job_id
        if q.job_state(rd) == q.DONE and job.job_id not in seen:
            rr = rd / q.RESULT_ROW_FILE
            if rr.exists():
                rwb.append_result(out, json.loads(rr.read_text(encoding="utf-8")))
                print(f"  added missing results.jsonl row for {job.job_id}")
            else:
                print(f"  WARNING: {job.job_id} has test_metrics.json but no {q.RESULT_ROW_FILE}; row not added")


def cmd_measure(runner, qcfg):
    """Seconds for data load, one train epoch and one val pass per variant and hidden size; metrics are discarded."""
    print("Measuring time only; val metrics are computed by the trainer but neither printed nor saved; "
          "the test split is not built.", flush=True)
    t0 = time.perf_counter()
    runner.data()
    timing = {"threads": NUM_THREADS, "interop_threads": torch.get_num_interop_threads(),
              "load_seconds": round(time.perf_counter() - t0, 2), "seed": 42, "variants": {},
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"data load {timing['load_seconds']} s", flush=True)
    for variant in qcfg["variants"]:
        t0 = time.perf_counter()
        runner.datasets(variant, include_test=False)
        entry = {"dataset_seconds": round(time.perf_counter() - t0, 2), "hidden": {}}
        for hidden in qcfg["hidden_candidates"]:
            job = q.Job(runner.mode, qcfg["models"][0], variant, 42, int(hidden), 1)
            tmp = ROOT / "runs" / "weak_baseline_cache" / f"timing_queue_{variant}_h{hidden}"
            tr = runner.trainer(job, tmp, include_test=False)
            t1 = time.perf_counter()
            tr.train_epoch()
            t2 = time.perf_counter()
            tr.validate()
            t3 = time.perf_counter()
            entry["hidden"][str(hidden)] = {"train_epoch_seconds": round(t2 - t1, 2), "val_seconds": round(t3 - t2, 2)}
            print(f"{qcfg['models'][0]} {variant} hidden {hidden}: train epoch {t2 - t1:.1f} s, "
                  f"val pass {t3 - t2:.1f} s", flush=True)
            shutil.rmtree(tmp, ignore_errors=True)
        timing["variants"][variant] = entry
    path = ROOT / qcfg["timing_file"]
    q.write_json_atomic(path, timing)
    print(f"timing -> {path}")
    try:
        print("plan this timing gives:", json.dumps(q.plan_from_timing(timing, qcfg)))
    except q.QueueStopped as e:
        print("NO PLAN:", e)


def legacy_dirs(runs_dir, jobs):
    names = {j.job_id for j in jobs}
    return sorted(p.name for p in runs_dir.glob("*_lstm_*") if p.is_dir() and p.name not in names)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-jobs", type=int, default=1)
    ap.add_argument("--cooldown-seconds", type=float, default=60.0)
    ap.add_argument("--measure", action="store_true", help="time one epoch per variant/hidden, then exit")
    ap.add_argument("--status", action="store_true", help="print plan and job states, run nothing")
    ap.add_argument("--queue", default="sequence_queue",
                    help="config section of configs/weak_baseline.yaml: sequence_queue (3.5a) or sequence_queue_35b")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    c = rwb.cfg()
    if args.queue not in c or not args.queue.startswith("sequence_queue"):
        print(f"No queue section {args.queue!r} in configs/weak_baseline.yaml")
        return 2
    qcfg = c[args.queue]
    nxt = ("cmd /c start /low /wait python scripts/run_stage35a_queue.py --max-jobs 1"
           + ("" if args.queue == "sequence_queue" else f" --queue {args.queue}"))
    print(wb.WEAK_ONLY_BANNER)
    print(f"queue: {args.queue}")
    print(thread_report(), flush=True)
    runner = Runner(c, qcfg)
    if args.measure:
        if qcfg.get("fixed_plan"):
            print("This queue has a fixed plan; nothing to measure.")
            return 2
        cmd_measure(runner, qcfg)
        print(f"\nNext: {nxt}")
        return 0
    runs_dir = ROOT / qcfg["out"] / "runs"
    progress = ROOT / qcfg["progress_csv"]
    try:
        plan = q.load_or_freeze_plan(ROOT / qcfg["plan_file"], ROOT / qcfg["timing_file"], qcfg)
        plan = q.freeze_addenda(ROOT / qcfg["plan_file"], plan, qcfg)
        print("plan:", json.dumps(plan["variants"]))
        for a in plan.get("addenda", []):
            print(f"addendum {a['name']}: {a['variant']} h{a['hidden']} e{a['epochs']} "
                  f"(hidden from {a.get('hidden_from', a['match_plan_of'])}, "
                  f"epochs from {a.get('epochs_from', a['match_plan_of'])}, added {a['added']})")
        jobs = q.build_jobs(qcfg, plan, runner.mode, c["seeds"])
        legacy = legacy_dirs(runs_dir, jobs)
        if legacy:
            print("not in this queue (left untouched):", ", ".join(legacy))
        if args.status:
            q.write_progress(progress, jobs, runs_dir)
            for j in jobs:
                print(f"  {j.job_id}: {q.job_state(runs_dir / j.job_id)}")
            print(f"progress -> {progress}")
            return 0
        reconcile_results(jobs, runs_dir, runner.out)
        q.run_queue(jobs, runs_dir, progress, runner, args.max_jobs, args.cooldown_seconds)
    except q.QueueStopped as e:
        print(f"\nSTOPPED: {e}", flush=True)
        return 3
    except KeyboardInterrupt:
        print("\nInterrupted. last.pt holds the last finished epoch; the next start resumes from it. "
              f"Progress: {progress}", flush=True)
        return 130
    print(f"progress -> {progress}")
    print(f"Next: {nxt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
