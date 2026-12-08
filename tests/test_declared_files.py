"""D50: files declared in the bundle manifest (sha256) and line endings.

- every text input of the bundle is LF in the working tree (no \\r\\n), and .gitattributes forces eol=lf for its
  extension (binary extensions: `binary`);
- runtime files (view.RUNTIME_INPUTS + model_page_artifacts): one changed byte -> warning strip on the page, the page
  keeps running;
- build-time files (rest of inputs_sha256): one changed byte -> check_demo reports "bundle cũ" and fails; the pages
  say nothing;
- envcheck: missing package -> name + install command, exit 2, no traceback.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

from smartcoach import envcheck
from smartcoach.dashboard import bundle as bd
from smartcoach.dashboard import text, view

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "outputs" / "dashboard_bundle"
TEXT_EXT = {".yaml", ".yml", ".csv", ".json", ".md", ".py", ".txt", ".toml"}
BINARY_EXT = {".pkl", ".parquet", ".png", ".npy", ".npz", ".zip", ".ttf", ".woff2"}
need_bundle = pytest.mark.skipif(not (BUNDLE / "manifest.json").exists(), reason="bundle is gitignored, not here")


def _declared() -> list:
    """Input paths of the bundle: from its manifest when present, else from the build code."""
    if (BUNDLE / "manifest.json").exists():
        m = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
        return sorted(set(m["inputs_sha256"]) | set(m["model_page_artifacts_sha256"]))
    p = bd.BundlePaths()
    rels = [v for v in vars(type(p)).values() if isinstance(v, str) and "/" in v and Path(v).suffix]
    return sorted(set(rels) | set(bd.MODEL_PAGE_ARTIFACTS))


def _gitattributes() -> dict:
    rules = {}
    for ln in (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if parts and not ln.startswith("#"):
            rules.setdefault(parts[0], set()).update(parts[1:])
    return rules


def test_text_inputs_are_lf_in_the_working_tree():
    """Tracked inputs only: git checks them out (eol=lf). Local-only inputs (gitignored, view.LOCAL_ONLY_PREFIXES)
    are copied by hand with their bytes as hashed; git never rewrites them."""
    tracked = [r for r in _declared() if not r.startswith(view.LOCAL_ONLY_PREFIXES)]
    assert "docs/limitations.md" in tracked
    bad = [r for r in tracked if Path(r).suffix in TEXT_EXT and (ROOT / r).exists()
           and b"\r\n" in (ROOT / r).read_bytes()]
    assert bad == []


def test_gitattributes_rule_for_every_input_extension():
    rules = _gitattributes()
    assert {"text=auto", "eol=lf"} <= rules["*"]
    for ext in sorted({Path(r).suffix for r in _declared()}):
        got = rules.get(f"*{ext}", set())
        if ext in BINARY_EXT:
            assert "binary" in got, ext
        else:
            assert ext in TEXT_EXT, f"unclassified input extension {ext}"
            assert {"text", "eol=lf"} <= got, ext


def test_every_input_is_runtime_or_build_time():
    m = {"inputs_sha256": {r: "0" * 64 for r in _declared() if r not in bd.MODEL_PAGE_ARTIFACTS},
         "model_page_artifacts_sha256": {r: "0" * 64 for r in bd.MODEL_PAGE_ARTIFACTS}}
    rt, bt = view.runtime_declared(m), view.build_time_declared(m)
    assert not set(rt) & set(bt)
    assert set(rt) | set(bt) == set(m["inputs_sha256"]) | set(m["model_page_artifacts_sha256"])
    assert "docs/limitations.md" in rt and "configs/feature_dictionary_vi.yaml" in rt
    for r in ("reports/numbers_registry.csv", "configs/dashboard_numbers.yaml",
              "outputs/3.5b/preds/preds_manifest.json"):
        assert r in bt or r not in m["inputs_sha256"]


def _one_byte_copy(rel: str, root: Path) -> None:
    dst = root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    b = bytearray((ROOT / rel).read_bytes())
    b[0] ^= 0x01
    dst.write_bytes(bytes(b))


def test_changed_files_detects_one_byte(tmp_path):
    rel = "docs/limitations.md"
    want = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    (tmp_path / "docs").mkdir()
    shutil.copyfile(ROOT / rel, tmp_path / rel)
    assert view.changed_files({rel: want}, tmp_path) == ([], [])
    _one_byte_copy(rel, tmp_path)
    assert view.changed_files({rel: want}, tmp_path) == ([rel], [])
    # absent: a local-only (gitignored) input is not a mismatch, a tracked one is
    assert view.changed_files({"data/real/weak_labels.csv": want}, tmp_path) == ([], ["data/real/weak_labels.csv"])
    assert view.changed_files({"configs/labeling.yaml": want}, tmp_path) == (["configs/labeling.yaml"], [])


def test_check_demo_reports_stale_bundle_for_build_time_input(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import check_demo
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    rel = "reports/numbers_registry.csv"
    man = {"inputs_sha256": {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()},
           "model_page_artifacts_sha256": {}}
    assert check_demo.declared_files(man, ROOT)["errors"] == []
    _one_byte_copy(rel, tmp_path)
    r = check_demo.declared_files(man, tmp_path)
    assert r["build_time_changed"] == [rel] and r["runtime_changed"] == []
    assert any(e.startswith("bundle cũ") for e in r["errors"])


def _bundle_copy(tmp_path, section: str, rel: str) -> Path:
    """Copy of the real bundle whose manifest says `rel` has other bytes than the file on disk (one byte flipped)."""
    d = tmp_path / "bundle"
    shutil.copytree(BUNDLE, d)
    b = bytearray((ROOT / rel).read_bytes())
    b[0] ^= 0x01
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    m[section][rel] = hashlib.sha256(bytes(b)).hexdigest()
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def _app(d: Path, page: str, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from smartcoach.llm import local
    monkeypatch.setattr(local, "status", lambda c, **k: local.Status(False))   # never reach Ollama (D45)
    view._load.cache_clear()
    monkeypatch.setenv("SMARTCOACH_BUNDLE", str(d))
    monkeypatch.setenv("SMARTCOACH_LLM_CACHE_DIR", str(d / "llm_cache_empty"))
    at = AppTest.from_file(str(ROOT / page), default_timeout=120).run()
    view._load.cache_clear()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def _strips(at) -> list:
    head = text.STALE_RUNTIME.split("{")[0]
    return [str(w.value) for w in at.warning if str(w.value).startswith(head)]


@need_bundle
@pytest.mark.parametrize("page,section,rel", [
    ("app/Home.py", "model_page_artifacts_sha256", "docs/limitations.md"),
    ("app/pages/3_Mo_hinh.py", "model_page_artifacts_sha256", "reports/3.5c/run1/1c_points.csv"),
    ("app/Home.py", "inputs_sha256", "configs/feature_dictionary_vi.yaml"),
])
def test_runtime_file_changed_shows_strip_and_page_runs(tmp_path, monkeypatch, page, section, rel):
    at = _app(_bundle_copy(tmp_path, section, rel), page, monkeypatch)
    strips = _strips(at)
    assert len(strips) == 1 and rel in strips[0]
    if page.endswith("3_Mo_hinh.py"):
        assert text.STALE_SECTION in [str(i.value) for i in at.info]


@need_bundle
def test_build_time_file_changed_is_silent_on_the_page(tmp_path, monkeypatch):
    at = _app(_bundle_copy(tmp_path, "inputs_sha256", "reports/numbers_registry.csv"), "app/Home.py", monkeypatch)
    assert _strips(at) == []


@need_bundle
def test_current_bundle_has_no_strip(monkeypatch):
    at = _app(BUNDLE, "app/Home.py", monkeypatch)
    assert _strips(at) == []


def test_envcheck_missing_package(capsys, monkeypatch):
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)          # pretend: not in a venv
    assert envcheck.check({"yaml": "pyyaml", "no_such_module_xyz": "no-such-pkg"}) == 2
    out = capsys.readouterr().out
    assert "CẢNH BÁO: không chạy trong venv" in out
    assert "no-such-pkg" in out and "requirements-lock.txt" in out and "--extra-index-url" in out
    assert "Traceback" not in out


def test_envcheck_ok_in_this_venv(capsys):
    assert envcheck.check() == 0
