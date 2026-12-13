"""Kiểm demo (4B, mục 4): đi qua 4 trang và cả 40 pha demo bằng Streamlit AppTest, với cấu hình đang có
(mặc định cache_only: true). Dùng sau `python scripts/unpack_demo.py <zip>` trên bản clone, khi Ollama đã tắt.

Kiểm:
- không trang nào có exception hay st.error (lỗi đỏ);
- thanh bên: "Câu giải thích AI: đã sinh sẵn (không gọi AI trực tiếp)" (hoặc "sẵn sàng" nếu Ollama đang chạy: báo ra), không có cảnh báo cache lệch;
- mỗi pha demo: ô LLM hiện đúng câu của cache; nguồn đúng (AI: ghi chú AI; câu mẫu sau khi AI trượt: "Câu mẫu tự
  động"); có ghi chú câu đầu/câu cuối do hệ thống tạo; ô "Xem dữ liệu đưa cho AI" đúng payload;
- Home: ô tổng quan; Bối cảnh: ô C1/C2 là câu mẫu tất định có ghi chú (D48); Mô hình: không có ô LLM.
- D50: mọi file khai báo trong manifest của bundle. Runtime (app đọc khi chạy: view.RUNTIME_INPUTS và
  model_page_artifacts) lệch: lỗi, và trang hiện dải cảnh báo. Build-time (phần còn lại của inputs_sha256, app không
  đọc) lệch: "bundle cũ", lỗi; giao diện không báo. File local-only (gitignore) vắng mặt: chỉ ghi chú.
Ghi kết quả ra stdout (và --json <file> nếu cần). Mã thoát: 0 không lỗi, 1 có lỗi, 2 dừng trước khi kiểm.

--fresh-clone (BẮT BUỘC trước khi đóng gói/chuyển gói demo, D50): clone commit HEAD sang thư mục tạm, TẠO VENV MỚI,
cài từ requirements-lock.txt (log pip ra file; pip lỗi thì FAIL ngay), pip install -e ., kiểm môi trường, chạy
unpack_demo.py với gói demo của HEAD, rồi chạy chính script này trong bản clone. Log ở outputs/fresh_clone_check/.

Chạy: python scripts/check_demo.py [--json outputs/demo_check.json]
      python scripts/check_demo.py --fresh-clone [--pack outputs/demo_pack_<commit>.zip] [--keep]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach import envcheck  # noqa: E402  (thư viện chuẩn; chạy trước mọi gói ngoài, D50)

if __name__ == "__main__" and "--fresh-clone" not in sys.argv and envcheck.check():
    sys.exit(2)

from streamlit.testing.v1 import AppTest  # noqa: E402

from smartcoach.dashboard import text as t  # noqa: E402
from smartcoach.dashboard import view  # noqa: E402
from smartcoach.dashboard.view import load_bundle  # noqa: E402
from smartcoach.llm import client  # noqa: E402
from smartcoach.llm.config import load_config  # noqa: E402
from smartcoach.llm.facts import build_facts, payload_json  # noqa: E402

TIMEOUT = 180


def _common(at, where, errs, notes):
    if at.exception:
        errs.append(f"{where}: exception {[str(e.value)[:200] for e in at.exception]}")
    if at.error:
        errs.append(f"{where}: lỗi đỏ {[str(e.value)[:200] for e in at.error]}")
    side = [str(c.value) for c in at.sidebar.caption]
    if t.LOCAL_CACHE_ONLY not in side:
        notes.append(f"{where}: thanh bên không báo '{t.LOCAL_CACHE_ONLY}': {side}")
    warns = [str(w.value) for w in at.sidebar.warning]
    if warns:
        errs.append(f"{where}: cảnh báo ở thanh bên {warns}")
    stale = [str(w.value) for w in at.warning if str(w.value).startswith(t.STALE_RUNTIME.split("{")[0])]
    if stale:
        errs.append(f"{where}: dải cảnh báo file runtime đã đổi {stale}")


def _expected(b, cfg, kind, key):
    f = build_facts(b, kind, key)
    return f, client.explain(f, cfg)        # cache_only: reads the cache, never builds a client


def declared_files(man: dict, root: Path = ROOT) -> dict:
    """D50: sha256 of every file the bundle manifest declares, split runtime / build-time (view.py)."""
    rt, rt_abs = view.changed_files(view.runtime_declared(man), root)
    bt, bt_abs = view.changed_files(view.build_time_declared(man), root)
    errs = [f"file runtime đã đổi sau khi dựng bundle: {rt}"] if rt else []
    if bt:
        errs.append(f"bundle cũ: input build-time đã đổi sau khi dựng bundle {bt}; dựng lại bundle")
    return {"runtime_changed": rt, "build_time_changed": bt, "absent_local_only": sorted(rt_abs + bt_abs),
            "errors": errs}


def check(app_root: Path = ROOT) -> dict:
    cfg = load_config()
    b = load_bundle()
    errs, notes, seen = [], [], {"LLM": 0, "mẫu": 0}
    decl = declared_files(b.manifest)
    errs += decl["errors"]
    if decl["absent_local_only"]:
        notes.append(f"{len(decl['absent_local_only'])} input local-only không có trên máy này (không kiểm sha256)")
    t0 = time.perf_counter()
    # Home
    at = AppTest.from_file(str(app_root / "app/Home.py"), default_timeout=TIMEOUT).run()
    _common(at, "Home", errs, notes)
    f, out = _expected(b, cfg, "overview", "overview")
    if not any(out["text"] == str(m.value) for m in at.markdown):
        errs.append("Home: ô tổng quan không hiện câu của cache")
    # Bối cảnh
    at = AppTest.from_file(str(app_root / "app/pages/2_Boi_canh.py"), default_timeout=TIMEOUT).run()
    _common(at, "Bối cảnh", errs, notes)
    from smartcoach.dashboard import context as ctx
    want = {k: _expected(b, cfg, "context_cell", k)[1]["text"] for k in ("C1", "C2")}   # D48: the template
    shown_ctx = set()
    for dim, cells in ctx.DIMENSIONS.items():          # every cell of every dimension: both comparisons appear
        for cell in cells:
            at.button_group(key="dim").set_value(dim)        # 4B-UI: segmented buttons, same keys
            at.run()
            at.button_group(key="cell").set_value(cell)
            at.run()
            _common(at, f"Bối cảnh {dim}/{cell}", errs, notes)
            md = [str(m.value) for m in at.markdown]
            hit = {k for k, v in want.items() if v in md}
            caps = [str(c.value) for c in at.caption]
            if hit and (t.LLM_FIXED_TEMPLATE_NOTE not in caps or t.LLM_AI_NOTE in caps
                        or any(e.label == t.LLM_FACTS_EXPANDER for e in at.expander)):
                errs.append(f"Bối cảnh {dim}/{cell}: ô bối cảnh phải là câu mẫu tất định có ghi chú, không ô dữ liệu AI")
            shown_ctx |= hit
    shown_ctx = sorted(shown_ctx)
    if shown_ctx != ["C1", "C2"]:
        errs.append(f"Bối cảnh: ô C1/C2 hiện câu của cache: {shown_ctx}")
    # Mô hình
    at = AppTest.from_file(str(app_root / "app/pages/3_Mo_hinh.py"), default_timeout=TIMEOUT).run()
    _common(at, "Mô hình", errs, notes)
    if any(e.label == t.LLM_FACTS_EXPANDER for e in at.expander):
        errs.append("Mô hình: có ô LLM (plan: không gọi LLM ở trang này)")
    # Possession: 40 pha demo
    P = b.possessions[b.possessions["in_demo"]]
    at = AppTest.from_file(str(app_root / "app/pages/1_Possession.py"), default_timeout=TIMEOUT).run()
    _common(at, "Possession", errs, notes)
    rows = []
    for pid, game in zip(P["possession_id"], P["game_id"]):
        at.sidebar.radio(key="scope").set_value("Demo")
        at.sidebar.selectbox(key="game").set_value(game)
        at.run()
        for k in ("cls", "agree"):
            try:
                at.sidebar.selectbox(key=k).set_value("(tất cả)")
            except KeyError:
                pass
        at.run()
        at.sidebar.selectbox(key="possession").set_value(pid)
        at.run()
        where = f"Possession {pid}"
        if at.exception or at.error:
            _common(at, where, errs, notes)
            continue
        f, out = _expected(b, cfg, "possession", pid)
        caps = [str(c.value) for c in at.caption]
        ok_text = any(out["text"] == str(m.value) for m in at.markdown)
        src = out["source"]
        if src == client.SOURCE_LLM:
            ok_note = t.LLM_AI_NOTE in caps and t.LLM_FALLBACK_NOTE not in caps
        else:
            ok_note = t.LLM_FALLBACK_NOTE in caps and t.LLM_AI_NOTE not in caps
        ok_comp = t.LLM_COMPOSED_NOTE in caps
        ok_src = t.LLM_SOURCE.format(source=client.SOURCE_CACHE) in caps
        exp = [e for e in at.expander if e.label == t.LLM_FACTS_EXPANDER]
        ok_payload = bool(exp) and exp[0].code[0].value == payload_json(f)
        seen[src] = seen.get(src, 0) + 1
        rows.append({"possession_id": pid, "source": src, "text": ok_text, "note": ok_note, "composed_note": ok_comp,
                     "source_caption": ok_src, "payload": ok_payload})
        for name, v in (("câu của cache", ok_text), ("ghi chú theo nguồn", ok_note), ("ghi chú câu đầu/cuối", ok_comp),
                        ("Nguồn: cache", ok_src), ("payload", ok_payload)):
            if not v:
                errs.append(f"{where}: sai {name} (nguồn {src})")
    return {"pages": 4, "demo_possessions": len(P), "checked": len(rows), "sources": seen,
            "template_items": sorted(r["possession_id"] for r in rows if r["source"] != client.SOURCE_LLM),
            "context_cells_shown": shown_ctx, "seconds": round(time.perf_counter() - t0, 1), "declared_files": decl,
            "errors": errs, "notes": notes, "items": rows}


TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
FRESH_DIR = ROOT / "outputs" / "fresh_clone_check"      # gitignore: logs of pip and of the check


def _run(cmd, cwd, log: Path, step: str) -> int:
    """Run one step; stdout+stderr appended to log. Returns the exit code."""
    import subprocess
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {step}: {' '.join(map(str, cmd))}\n")
        fh.flush()
        return subprocess.run([str(c) for c in cmd], cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace").returncode


def _rmtree(d: Path) -> None:
    import os
    import shutil
    import stat

    def onerr(func, path, _):
        os.chmod(path, stat.S_IWRITE)
        func(path)
    shutil.rmtree(d, onerror=onerr)


def fresh_clone(pack: Path = None, keep: bool = False) -> int:
    """Clone HEAD to a temp dir, NEW venv from requirements-lock.txt, unpack the demo pack, run check_demo there.
    A failing pip install fails at once. The temp dir (bundle with human labels) is removed unless keep."""
    import subprocess
    import tempfile
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True,
                                    encoding="utf-8").stdout.strip()
    if git("status", "--porcelain", "--untracked-files=no"):
        print("dừng: cây làm việc có file tracked chưa commit; bản clone chỉ có HEAD, commit trước")
        return 2
    head = git("rev-parse", "HEAD")
    pack = Path(pack) if pack else ROOT / "outputs" / f"demo_pack_{head[:7]}.zip"
    if not pack.exists():
        print(f"dừng: không có gói demo {pack}; chạy python scripts/pack_demo.py trước")
        return 2
    out = FRESH_DIR / head[:7]
    out.mkdir(parents=True, exist_ok=True)
    log = out / "pip_and_steps.log"
    log.write_text(f"fresh clone check of {head}, pack {pack.name}\n", encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="smartcoach_fresh_"))
    repo = tmp / "repo"
    res = {"commit": head, "pack": pack.name, "steps": {}, "log": str(log.relative_to(ROOT))}

    def step(name, cmd, cwd):
        t0 = time.perf_counter()
        rc = _run(cmd, cwd, log, name)
        res["steps"][name] = {"rc": rc, "seconds": round(time.perf_counter() - t0, 1)}
        print(f"  {name}: {'đạt' if rc == 0 else f'LỖI (mã {rc})'} ({res['steps'][name]['seconds']} s)")
        return rc == 0

    ok = False
    try:
        print(f"bản clone mới: {repo}")
        if not step("git clone", ["git", "clone", "--no-hardlinks", "--quiet", str(ROOT), str(repo)], tmp):
            return 1
        crlf = [ln for ln in subprocess.run(["git", "ls-files", "--eol"], cwd=repo, capture_output=True, text=True,
                                            encoding="utf-8").stdout.splitlines() if "w/crlf" in ln]
        res["clone_w_crlf"] = len(crlf)
        print(f"  file w/crlf trong bản clone: {len(crlf)}")
        if crlf:
            return 1
        if not step("venv mới", [sys.executable, "-m", "venv", repo / ".venv"], repo):
            return 1
        py = repo / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / "python"
        if not step("pip install -r requirements-lock.txt",
                    [py, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements-lock.txt",
                     "--extra-index-url", TORCH_INDEX], repo):
            print(f"FAIL: pip install lỗi, xem {log}")
            return 1
        if not step("pip install -e .", [py, "-m", "pip", "install", "--disable-pip-version-check", "-e", "."], repo):
            print(f"FAIL: pip install -e . lỗi, xem {log}")
            return 1
        probe = subprocess.run([str(py), "-c", "import sys, yaml, pandas, pyarrow, streamlit, plotly; "
                                "print(sys.executable)"], cwd=repo, capture_output=True, text=True)
        exe = probe.stdout.strip()
        res["python"] = exe
        in_venv = probe.returncode == 0 and Path(exe).resolve().is_relative_to((repo / ".venv").resolve())
        print(f"  kiểm môi trường: {'đạt' if in_venv else 'LỖI'} ({exe or probe.stderr.strip()[-200:]})")
        if not in_venv:
            return 1
        if not step("unpack_demo", [py, "scripts/unpack_demo.py", pack], repo):
            return 1
        cj = out / "demo_check.json"
        ok = step("check_demo", [py, "scripts/check_demo.py", "--json", cj], repo)
        if cj.exists():
            r = json.loads(cj.read_text(encoding="utf-8"))
            res["check"] = {k: r[k] for k in ("pages", "checked", "demo_possessions", "sources", "errors", "notes")}
            print(f"  4 trang, {r['checked']}/{r['demo_possessions']} pha, nguồn {r['sources']}, "
                  f"{len(r['errors'])} lỗi")
            for e in r["errors"]:
                print("  LỖI:", e)
        return 0 if ok else 1
    finally:
        res["passed"] = ok
        (out / "fresh_clone.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        if keep:
            print(f"giữ bản clone (CHỨA NHÃN NGƯỜI, xóa khi xong): {tmp}")
        else:
            _rmtree(tmp)
        print("fresh clone: ĐẠT" if ok else "fresh clone: KHÔNG ĐẠT")


def summary_line(r: dict) -> str:
    """Console summary. Only the NUMBER of template items, never their ids: A and B are rating a sample that
    overlaps the demo, and the ids next to the source would unblind them (D55)."""
    return (f"4 trang, {r['checked']}/{r['demo_possessions']} pha demo kiểm, nguồn {r['sources']}, "
            f"số câu mẫu {len(r['template_items'])}, ô bối cảnh có trên trang {r['context_cells_shown']}, "
            f"{r['seconds']} s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    ap.add_argument("--fresh-clone", action="store_true",
                    help="clone HEAD, venv mới từ requirements-lock.txt, unpack gói demo, chạy kiểm trong bản clone")
    ap.add_argument("--pack", default=None, help="gói demo cho --fresh-clone (mặc định outputs/demo_pack_<HEAD>.zip)")
    ap.add_argument("--keep", action="store_true", help="--fresh-clone: giữ thư mục tạm")
    a = ap.parse_args(argv)
    if a.fresh_clone:
        return fresh_clone(a.pack, a.keep)
    from smartcoach.llm import live
    if live.enabled():                       # D53: the demo check is always of the default (cache) mode
        os.environ.pop(live.ENV, None)
        print(f"ghi chú: bỏ {live.ENV} trong lượt kiểm này; check_demo kiểm chế độ mặc định (cache)")
    cfg = load_config()
    if not cfg.cache_only:
        print("dừng: configs/llm.yaml có cache_only: false; demo kiểm với cache_only: true")
        return 2
    r = check()
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(summary_line(r))
    for n in r["notes"]:
        print("ghi chú:", n)
    for e in r["errors"]:
        print("LỖI:", e)
    print("không có lỗi" if not r["errors"] else f"{len(r['errors'])} lỗi")
    return 0 if not r["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
