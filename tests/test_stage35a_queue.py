"""Phase 3.5a sequence queue (WEAK-LABEL ONLY): job states, skip/resume/stop rules, time-only plan."""

import ast
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from smartcoach.training import stage35a_queue as q

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_stage35a_queue.py"
MODULE = ROOT / "src" / "smartcoach" / "training" / "stage35a_queue.py"


def _jobs(seeds=(42, 43, 44)):
    return [q.Job("C5", "lstm", "raw", s, 32, 4) for s in seeds]


def _done(run_dir):
    run_dir.mkdir(parents=True)
    (run_dir / "test_metrics.json").write_text(json.dumps({"macro_f1": 0.5}), encoding="utf-8")


def _progress(path):
    with open(path, encoding="utf-8") as f:
        return {r["job_id"]: r for r in csv.DictReader(l for l in f if not l.startswith("#"))}


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, job, run_dir, resume):
        self.calls.append((job.job_id, resume))
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "test_metrics.json").write_text(json.dumps({"macro_f1": 0.1}), encoding="utf-8")


def test_job_state_from_disk(tmp_path):
    assert q.job_state(tmp_path / "none") == q.ABSENT
    _done(tmp_path / "done")
    assert q.job_state(tmp_path / "done") == q.DONE
    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "last.pt").write_bytes(b"x")
    assert q.job_state(tmp_path / "ckpt") == q.PARTIAL_CHECKPOINT
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "metrics_history.csv").write_text("epoch\n", encoding="utf-8")
    assert q.job_state(tmp_path / "empty") == q.PARTIAL_EMPTY
    for sign in (q.TEST_MARKER, "confusion_matrix.csv", "test_metrics.json.tmp"):
        d = tmp_path / f"touched_{sign}"
        d.mkdir()
        (d / "last.pt").write_bytes(b"x")
        (d / sign).write_text("x", encoding="utf-8")
        assert q.job_state(d) == q.TEST_TOUCHED, sign
    bad = tmp_path / "half_written"
    bad.mkdir()
    (bad / "test_metrics.json").write_text('{"macro_f1": 0.', encoding="utf-8")
    assert q.job_state(bad) == q.TEST_TOUCHED


def test_queue_skips_done_and_respects_max_jobs(tmp_path):
    jobs = _jobs()
    runs, prog = tmp_path / "runs", tmp_path / "progress.csv"
    _done(runs / jobs[0].job_id)
    runner, naps = FakeRunner(), []
    ran = q.run_queue(jobs, runs, prog, runner, max_jobs=1, cooldown_seconds=60, sleep=naps.append, log=lambda s: None)
    assert ran == [jobs[1].job_id] and runner.calls == [(jobs[1].job_id, False)]
    assert naps == []  # no cooldown after the last job of this call
    rows = _progress(prog)
    assert rows[jobs[0].job_id]["status"] == q.DONE and rows[jobs[1].job_id]["status"] == q.DONE
    assert rows[jobs[2].job_id]["status"] == q.ABSENT
    ran = q.run_queue(jobs, runs, prog, runner, max_jobs=5, cooldown_seconds=60, sleep=naps.append, log=lambda s: None)
    assert ran == [jobs[2].job_id] and naps == []
    assert q.run_queue(jobs, runs, prog, runner, max_jobs=5, sleep=naps.append, log=lambda s: None) == []
    assert len(runner.calls) == 2  # done jobs (with test_metrics.json) are never run again


def test_queue_cooldown_between_jobs(tmp_path):
    naps = []
    q.run_queue(_jobs(), tmp_path / "runs", tmp_path / "p.csv", FakeRunner(), max_jobs=3, cooldown_seconds=60,
                sleep=naps.append, log=lambda s: None)
    assert naps == [60, 60]


def test_queue_resumes_checkpoint_and_restarts_empty(tmp_path):
    jobs = _jobs((42, 43))
    runs = tmp_path / "runs"
    (runs / jobs[0].job_id).mkdir(parents=True)
    (runs / jobs[0].job_id / "last.pt").write_bytes(b"x")
    (runs / jobs[1].job_id).mkdir(parents=True)
    (runs / jobs[1].job_id / "stray.txt").write_text("x", encoding="utf-8")
    runner, logs = FakeRunner(), []
    q.run_queue(jobs, runs, tmp_path / "p.csv", runner, max_jobs=2, cooldown_seconds=0, log=logs.append)
    assert runner.calls == [(jobs[0].job_id, True), (jobs[1].job_id, False)]
    assert not (runs / jobs[1].job_id / "stray.txt").exists()
    assert any("Deleting" in s and jobs[1].job_id in s for s in logs)


def test_queue_stops_when_test_touched_without_result(tmp_path):
    jobs = _jobs()
    runs = tmp_path / "runs"
    d = runs / jobs[2].job_id
    d.mkdir(parents=True)
    (d / "last.pt").write_bytes(b"x")
    (d / q.TEST_MARKER).write_text("x", encoding="utf-8")
    runner = FakeRunner()
    with pytest.raises(q.QueueStopped):
        q.run_queue(jobs, runs, tmp_path / "p.csv", runner, max_jobs=3, log=lambda s: None)
    assert runner.calls == [] and (d / "last.pt").exists() and (d / q.TEST_MARKER).exists()
    assert _progress(tmp_path / "p.csv")[jobs[2].job_id]["status"] == q.TEST_TOUCHED


def test_plan_uses_time_only_and_freezes(tmp_path):
    qcfg = {"variants": ["raw", "resample32"], "budget_seconds": 300, "safety": 0.9, "epochs_min": 8,
            "epochs_max": 20, "hidden_candidates": [64, 32]}
    timing = {"load_seconds": 10, "threads": 3, "variants": {
        "raw": {"dataset_seconds": 2, "hidden": {"64": {"train_epoch_seconds": 30, "val_seconds": 6},
                                                 "32": {"train_epoch_seconds": 15, "val_seconds": 4}}},
        "resample32": {"dataset_seconds": 5, "hidden": {"64": {"train_epoch_seconds": 8, "val_seconds": 2},
                                                        "32": {"train_epoch_seconds": 5, "val_seconds": 1}}}}}
    plan = q.plan_from_timing(timing, qcfg)
    # raw: h64 fits floor(0.9*(300-12-6)/36)=7 < 8 -> h32: floor(0.9*(300-12-4)/19)=13
    assert plan["raw"]["hidden"] == 32 and plan["raw"]["epochs"] == 13
    # resample32: h64 fits floor(0.9*(300-15-2)/10)=25 -> capped at 20
    assert plan["resample32"] == {"hidden": 64, "epochs": 20, "epoch_seconds": 10.0, "epochs_fitting_budget": 25}
    slow = json.loads(json.dumps(timing))
    slow["variants"]["raw"]["hidden"]["32"]["train_epoch_seconds"] = 100
    with pytest.raises(q.QueueStopped):
        q.plan_from_timing(slow, qcfg)
    tp, pp = tmp_path / "timing.json", tmp_path / "plan.json"
    with pytest.raises(q.QueueStopped):
        q.load_or_freeze_plan(pp, tp, qcfg)  # no timing yet
    tp.write_text(json.dumps(timing), encoding="utf-8")
    first = q.load_or_freeze_plan(pp, tp, qcfg)
    tp.write_text(json.dumps(slow), encoding="utf-8")
    assert q.load_or_freeze_plan(pp, tp, qcfg) == first  # frozen
    jobs = q.build_jobs({"models": ["lstm"], "variants": qcfg["variants"]}, first, "C5", [42, 43, 44])
    assert len(jobs) == 6 and {j.model for j in jobs} == {"lstm"}
    assert jobs[0].job_id == "C5_lstm_raw_h32_e13_s42"


def _load_script():
    spec = importlib.util.spec_from_file_location("run_stage35a_queue", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_runner(mod, tmp_path):
    from smartcoach.training import weak_baselines as wb

    rng = np.random.default_rng(3)
    trajs = [rng.uniform(0, 50, size=(int(rng.integers(10, 30)), 11, 2)) for _ in range(48)]
    labels = rng.integers(0, 5, 48)
    c = mod.rwb.cfg()
    qcfg = {**c["sequence_queue"], "out": str(tmp_path / "out")}
    runner = mod.Runner(c, qcfg)
    runner.out = tmp_path / "out"
    runner.out.mkdir()
    runner._data = {"pkl_sha": "tiny"}
    runner._ds[("raw", True)] = {"train": wb.WeakSequenceDataset(trajs[:32], labels[:32]),
                                 "val": wb.WeakSequenceDataset(trajs[32:40], labels[32:40]),
                                 "test": wb.WeakSequenceDataset(trajs[40:], labels[40:])}
    return runner


def _history(run_dir):
    return (run_dir / "metrics_history.csv").read_text(encoding="utf-8")


def test_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    mod = _load_script()
    job = q.Job("C5", "lstm", "raw", 42, 8, 4)
    runner = _tiny_runner(mod, tmp_path)
    full = tmp_path / "full" / job.job_id
    q.run_queue([job], tmp_path / "full", tmp_path / "pf.csv", runner, max_jobs=1, log=lambda s: None)
    assert q.job_state(full) == q.DONE and not (full / q.TEST_MARKER).exists()

    real_seed = q.epoch_seed

    def interrupt_before_epoch_3(seed, completed):
        if completed == 2:
            raise KeyboardInterrupt
        return real_seed(seed, completed)

    runs = tmp_path / "split"
    monkeypatch.setattr(q, "epoch_seed", interrupt_before_epoch_3)
    with pytest.raises(KeyboardInterrupt):
        q.run_queue([job], runs, tmp_path / "ps.csv", runner, max_jobs=1, log=lambda s: None)
    part = runs / job.job_id
    assert q.job_state(part) == q.PARTIAL_CHECKPOINT and not (part / "test_metrics.json").exists()
    assert _progress(tmp_path / "ps.csv")[job.job_id]["status"] == "interrupted"
    monkeypatch.setattr(q, "epoch_seed", real_seed)
    calls = []
    q.run_queue([job], runs, tmp_path / "ps.csv", lambda j, d, r: (calls.append(r), runner(j, d, r)),
                max_jobs=1, log=lambda s: None)
    assert calls == [True]
    assert _history(part) == _history(full)
    a = json.loads((full / "test_metrics.json").read_text(encoding="utf-8"))
    b = json.loads((part / "test_metrics.json").read_text(encoding="utf-8"))
    assert a["macro_f1"] == b["macro_f1"] and a["confusion_matrix"] == b["confusion_matrix"]
    rows = [json.loads(l) for l in open(runner.out / "results.jsonl", encoding="utf-8") if not l.startswith("#")]
    assert [r["job_id"] for r in rows] == [job.job_id, job.job_id]  # one row per run directory
    assert rows[0]["features"] == "perframe54_raw_h8_e4" and rows[0]["hidden"] == 8


def test_resume_refuses_other_settings(tmp_path, monkeypatch):
    mod = _load_script()
    runner = _tiny_runner(mod, tmp_path)
    job = q.Job("C5", "lstm", "raw", 42, 8, 3)
    real_seed = q.epoch_seed
    monkeypatch.setattr(q, "epoch_seed", lambda s, c: (_ for _ in ()).throw(KeyboardInterrupt) if c == 1 else real_seed(s, c))
    with pytest.raises(KeyboardInterrupt):
        q.run_queue([job], tmp_path / "r", tmp_path / "p.csv", runner, log=lambda s: None)
    monkeypatch.setattr(q, "epoch_seed", real_seed)
    runner._data = {"pkl_sha": "other-data"}
    with pytest.raises(q.QueueStopped):
        q.run_queue([job], tmp_path / "r", tmp_path / "p.csv", runner, log=lambda s: None)
    assert q.job_state(tmp_path / "r" / job.job_id) == q.PARTIAL_CHECKPOINT


def test_thread_limits_come_from_train_config():
    mod = _load_script()
    from smartcoach.config import load_config

    cpu = load_config(ROOT / "configs" / "train.yaml")["cpu"]
    assert (mod.NUM_THREADS, mod.XGB_N_JOBS) == (cpu["num_threads"], cpu["xgboost_n_jobs"])
    assert "torch intra-op" in mod.thread_report()


def test_queue_files_read_no_hand_labels():
    manual = ("smartcoach.labeling.annotation", "smartcoach.labeling.report", "import_annotations")
    for path in (MODULE, SCRIPT):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        assert not any(m.startswith(manual) for m in imported), path
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert "meta" not in attrs


def _frozen_plan(path):
    plan = {"created": "2026-11-11T11:33:15", "rule": "time only", "budget_seconds": 300,
            "variants": {"raw": {"hidden": 64, "epochs": 8}, "resample32": {"hidden": 64, "epochs": 20}}}
    path.write_text(json.dumps(plan), encoding="utf-8")
    return plan


ADDENDA_QCFG = {"models": ["lstm"], "variants": ["raw", "resample32"],
                "addenda": [{"name": "matched_epoch", "variant": "resample32", "match_plan_of": "raw"}]}


def test_matched_epoch_addendum_listed_after_old_jobs(tmp_path):
    pp = tmp_path / "plan.json"
    old_plan = _frozen_plan(pp)
    old_ids = [j.job_id for j in q.build_jobs(ADDENDA_QCFG, old_plan, "C5", [42, 43, 44])]
    plan = q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), ADDENDA_QCFG)
    on_disk = json.loads(pp.read_text(encoding="utf-8"))
    assert on_disk["variants"] == old_plan["variants"] and on_disk["created"] == old_plan["created"]
    assert [(a["variant"], a["hidden"], a["epochs"]) for a in on_disk["addenda"]] == [("resample32", 64, 8)]
    ids = [j.job_id for j in q.build_jobs(ADDENDA_QCFG, plan, "C5", [42, 43, 44])]
    assert ids[:6] == old_ids  # old jobs unchanged, same order
    assert ids[6:] == [f"C5_lstm_resample32_h64_e8_s{s}" for s in (42, 43, 44)]
    # frozen: a later config change does not alter the recorded addendum
    changed = {**ADDENDA_QCFG, "addenda": [{"name": "matched_epoch", "variant": "resample32", "match_plan_of": "resample32"}]}
    assert q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), changed)["addenda"] == on_disk["addenda"]
    assert json.loads(pp.read_text(encoding="utf-8")) == on_disk


def test_addendum_jobs_skipped_when_done_and_old_jobs_untouched(tmp_path):
    pp = tmp_path / "plan.json"
    _frozen_plan(pp)
    plan = q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), ADDENDA_QCFG)
    jobs = q.build_jobs(ADDENDA_QCFG, plan, "C5", [42, 43, 44])
    runs, prog = tmp_path / "runs", tmp_path / "progress.csv"
    old_done = runs / "C5_lstm_raw_h64_e8_s42"
    _done(old_done)
    before = (old_done / "test_metrics.json").read_bytes()
    for j in jobs[:6]:  # all old jobs finished
        if not (runs / j.job_id).exists():
            _done(runs / j.job_id)
    _done(runs / "C5_lstm_resample32_h64_e8_s42")  # first addendum job finished
    runner = FakeRunner()
    ran = q.run_queue(jobs, runs, prog, runner, max_jobs=10, cooldown_seconds=0, log=lambda s: None)
    assert ran == ["C5_lstm_resample32_h64_e8_s43", "C5_lstm_resample32_h64_e8_s44"]
    assert all(not jid.startswith("C5_lstm_raw") and "_e20_" not in jid for jid, _ in runner.calls)
    assert (old_done / "test_metrics.json").read_bytes() == before
    rows = _progress(prog)
    assert len(rows) == 9 and all(r["status"] == q.DONE for r in rows.values())
    assert q.run_queue(jobs, runs, prog, runner, max_jobs=10, log=lambda s: None) == []


def test_no_addenda_keeps_original_six_jobs(tmp_path):
    pp = tmp_path / "plan.json"
    plan = _frozen_plan(pp)
    qcfg = {"models": ["lstm"], "variants": ["raw", "resample32"]}
    assert q.freeze_addenda(pp, dict(plan), qcfg) == plan
    assert len(q.build_jobs(qcfg, plan, "C5", [42, 43, 44])) == 6


ADDENDA2_QCFG = {"models": ["lstm"], "variants": ["raw", "resample32"],
                 "addenda": ADDENDA_QCFG["addenda"] + [
                     {"name": "matched_epoch_raw_e20", "variant": "raw", "match_plan_of": "raw",
                      "epochs_from": "resample32"}]}


def test_second_addendum_raw_e20_listed_last_and_first_addendum_unchanged(tmp_path):
    pp = tmp_path / "plan.json"
    old_plan = _frozen_plan(pp)
    plan1 = q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), ADDENDA_QCFG)
    first = json.loads(pp.read_text(encoding="utf-8"))["addenda"]
    ids1 = [j.job_id for j in q.build_jobs(ADDENDA_QCFG, plan1, "C5", [42, 43, 44])]
    plan2 = q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), ADDENDA2_QCFG)
    on_disk = json.loads(pp.read_text(encoding="utf-8"))
    assert on_disk["variants"] == old_plan["variants"] and on_disk["created"] == old_plan["created"]
    assert on_disk["addenda"][0] == first[0]  # first addendum untouched
    second = on_disk["addenda"][1]
    assert (second["variant"], second["hidden"], second["epochs"]) == ("raw", 64, 20)
    assert (second["hidden_from"], second["epochs_from"]) == ("raw", "resample32")
    ids = [j.job_id for j in q.build_jobs(ADDENDA2_QCFG, plan2, "C5", [42, 43, 44])]
    assert ids[:9] == ids1  # raw e8, resample32 e20, resample32 e8 keep their order
    assert ids[9:] == [f"C5_lstm_raw_h64_e20_s{s}" for s in (42, 43, 44)]
    # frozen: later config changes alter neither addendum
    changed = {**ADDENDA2_QCFG, "addenda": [dict(a, epochs_from="raw") for a in ADDENDA2_QCFG["addenda"]]}
    assert q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), changed)["addenda"] == on_disk["addenda"]
    assert json.loads(pp.read_text(encoding="utf-8")) == on_disk


def test_raw_e20_jobs_skipped_when_done_and_finished_runs_untouched(tmp_path):
    pp = tmp_path / "plan.json"
    _frozen_plan(pp)
    plan = q.freeze_addenda(pp, json.loads(pp.read_text(encoding="utf-8")), ADDENDA2_QCFG)
    jobs = q.build_jobs(ADDENDA2_QCFG, plan, "C5", [42, 43, 44])
    runs, prog = tmp_path / "runs", tmp_path / "progress.csv"
    for s in (42, 43, 44):
        _done(runs / f"C5_lstm_raw_h64_e8_s{s}")
    before = {p: p.read_bytes() for p in runs.rglob("test_metrics.json")}
    runner = FakeRunner()
    ran = q.run_queue(jobs, runs, prog, runner, max_jobs=1, cooldown_seconds=0, log=lambda s: None)
    assert ran == ["C5_lstm_resample32_h64_e20_s42"]  # resample32 e20 still first
    ran = q.run_queue(jobs, runs, prog, runner, max_jobs=20, cooldown_seconds=0, log=lambda s: None)
    assert ran[-3:] == [f"C5_lstm_raw_h64_e20_s{s}" for s in (42, 43, 44)] and len(ran) == 8
    assert all(p.read_bytes() == b for p, b in before.items())
    rows = _progress(prog)
    assert len(rows) == 12 and all(r["status"] == q.DONE for r in rows.values())
    assert q.run_queue(jobs, runs, prog, runner, max_jobs=20, log=lambda s: None) == []
