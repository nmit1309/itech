"""
data/splits/excluded_ids_602.csv (id-only export, v1.0.1): regression against the raw sources and the locked
OOF file, and the loader's refusals. Reads id columns only; no hand label.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from smartcoach.config import load_config
from smartcoach.training import weak_baselines as wb

ROOT = Path(__file__).resolve().parents[1]
SOURCES = load_config(ROOT / "configs" / "weak_baseline.yaml")["annotated_sources"]
FILE = ROOT / SOURCES["excluded_ids_file"]


def test_file_is_committed_with_its_sha256():
    assert FILE.exists()
    digest = wb.file_sha256(FILE)
    assert digest == SOURCES["excluded_ids_sha256"]
    assert FILE.with_suffix(".sha256").read_text(encoding="utf-8").split()[0] == digest
    ids = wb.read_excluded_ids_file(FILE, SOURCES["excluded_ids_sha256"])
    assert len(ids) == 602


def test_training_reads_only_the_id_file():
    assert wb.annotated_source_files(SOURCES) == [SOURCES["excluded_ids_file"]]
    excluded = wb.annotated_ids(SOURCES, ROOT)
    assert list(excluded) == [wb.EXCLUDED_IDS_KEY] and len(excluded[wb.EXCLUDED_IDS_KEY]) == 602


def test_identical_to_the_list_from_raw_sources():
    missing = [f for f in wb.annotated_raw_source_files(SOURCES) if not (ROOT / f).exists()]
    if missing:
        pytest.skip(f"raw sources not on disk (fresh clone): {missing}")
    raw = set().union(*wb.annotated_ids_from_sources(SOURCES, ROOT).values())
    assert raw == wb.read_excluded_ids_file(FILE)
    text = "possession_id\n" + "".join(f"{i}\n" for i in sorted(raw))
    assert FILE.read_bytes() == text.encode("utf-8")


def test_identical_to_the_locked_oof_exclusion():
    oof_p = ROOT / "outputs" / "3d" / "tactic_oof.parquet"
    if not oof_p.exists():
        pytest.skip("outputs/3d/tactic_oof.parquet not on disk")
    oof = pd.read_parquet(oof_p, columns=["possession_id", "excluded_from_fit"])
    in_data = set(oof.loc[oof["excluded_from_fit"], "possession_id"])
    ids = wb.read_excluded_ids_file(FILE)
    # every id of the file that is a pipeline possession was excluded from fit, and nothing else was
    assert in_data == ids & set(oof["possession_id"])


def test_loader_refusals(tmp_path):
    p = tmp_path / "ids.csv"
    p.write_text("possession_id\n0021500001_0001\n0021500001_0002\n", encoding="utf-8")
    assert wb.read_excluded_ids_file(p, wb.file_sha256(p)) == {"0021500001_0001", "0021500001_0002"}
    with pytest.raises(ValueError):
        wb.read_excluded_ids_file(p, "0" * 64)
    for body in ("possession_id,label\n0021500001_0001,isolation\n", "possession_id\nA\nA\n"):
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            wb.read_excluded_ids_file(p)


def test_configured_file_replaces_raw_sources(tmp_path):
    (tmp_path / "ids.csv").write_text("possession_id\nX1\n", encoding="utf-8")
    src = {"key_csv": "missing_key.csv", "stage2_sheet_labeled": "missing_sheet.csv", "excluded_ids_file": "ids.csv"}
    assert wb.missing_annotated_sources(src, tmp_path) == []
    assert wb.annotated_ids(src, tmp_path) == {"excluded_ids_file": {"X1"}}
    (tmp_path / "ids.csv").unlink()
    assert wb.missing_annotated_sources(src, tmp_path) == ["ids.csv"]
    assert wb.annotated_ids(src, tmp_path) == {}


def test_export_script_check_passes():
    missing = [f for f in wb.annotated_raw_source_files(SOURCES) if not (ROOT / f).exists()]
    if missing:
        pytest.skip("raw sources not on disk")
    spec = importlib.util.spec_from_file_location("export_excluded_ids", ROOT / "scripts" / "export_excluded_ids.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.from_sources() == sorted(wb.read_excluded_ids_file(FILE))
