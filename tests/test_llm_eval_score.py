"""Tính điểm chấm câu giải thích (scripts/llm_eval_score.py, reports/4b_llm_eval.md; D55, D56, D57).
Không đọc file gitignore (xlsx, gói chấm, khóa): chỉ kiểm hàm thuần, JSON kết quả đã commit và chữ báo cáo."""
from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "reports/llm/llm_eval_scores.json"
REPORT = ROOT / "reports/4b_llm_eval.md"


def _mod():
    spec = importlib.util.spec_from_file_location("llm_eval_score", ROOT / "scripts/llm_eval_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_item_id_restored_from_numeric_cells():
    m = _mod()
    assert m.norm_item_id("49d39916") == "49d39916"
    assert m.norm_item_id("85983433.0") == "85983433"
    assert m.norm_item_id("8.5983433E7") == "85983433"
    assert m.norm_item_id("00012345") == "00012345"
    with pytest.raises(ValueError):
        m.norm_item_id("1.5")
    with pytest.raises(ValueError):
        m.norm_item_id("Long cells are shortened")


def test_self_declaration_mapping_d57():
    m = _mod()
    row = {"da_xem_auto_metrics": "khong", "da_xem_demo_check": "khong", "de_y_the_nguon_dashboard": "khong"}
    assert m.declared(row) == "không"
    assert m.declared({**row, "da_xem_demo_check": "co"}) == "có"
    assert m.declared({**row, "de_y_the_nguon_dashboard": ""}) == "không rõ"


def test_read_xlsx_stdlib(tmp_path):
    m = _mod()
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    p = tmp_path / "t.xlsx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns} {rns}><sheets><sheet name="S" sheetId="1" r:id="rId1"/>'
                                      f'</sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst {ns}><si><t>item_id</t></si><si><t>ab</t></si></sst>')
        z.writestr("xl/worksheets/sheet1.xml",
                   f'<worksheet {ns}><sheetData><row r="1"><c r="A1" t="s"><v>0</v></c></row>'
                   f'<row r="2"><c r="A2" t="s"><v>1</v></c><c r="D2"><v>3.0</v></c></row>'
                   f'<row r="3"><c r="A3"/></row></sheetData></worksheet>')
    rows = m.read_xlsx(p)["S"]
    assert len(rows) == 2                       # empty row dropped
    assert rows[1]["A"] == "ab" and rows[1]["D"] == "3.0" and rows[1]["D_numeric"]


def test_committed_scores_consensus_and_no_agreement_statistic():
    d = json.loads(SCORES.read_text(encoding="utf-8"))
    assert d["deviation"] == "D56" and d["independence"]["identical"]
    assert "không tính" in d["independence"]["agreement_statistics"]
    text = json.dumps(d, ensure_ascii=False).lower()
    assert "kappa\":" not in text and "cohen" not in text
    for sh in d["integrity"]["sheets"].values():
        assert sh["text_mismatches"] == 0 and sh["blank_scores"] == 0 and sh["out_of_range_scores"] == 0
        assert sh["same_ids_as_pack"] and sh["same_ids_as_prereg_sample"]
    crit = d["blind"]["criteria"]
    assert sum(crit["de_hieu"]["dist"].values()) == d["blind"]["n"] == 30
    # quy tắc kappa của prereg: kích hoạt ở 2 tiêu chí, không ở "dễ hiểu"
    assert crit["dung_facts"]["kappa_rule_triggered"] and crit["khong_noi_qua"]["kappa_rule_triggered"]
    assert not crit["de_hieu"]["kappa_rule_triggered"]
    # bước mù không chứa nguồn câu; phần mở khóa gắn nhãn không mù
    assert "source" not in json.dumps(d["blind"]) and "KHÔNG MÙ" in d["unblinded"]["label"]
    assert "possession_id" not in text and "00215" not in text


def test_report_wording():
    t = REPORT.read_text(encoding="utf-8")
    assert "KHÁM PHÁ" in t and "88bde85" in t and "D56" in t and "D57" in t
    assert "## 5. Lỗi nghĩa phát hiện ngoài mẫu chấm" in t                   # amendment D54-overview
    assert "đã xem nguồn: có/không/không rõ" in t.lower()                     # cột của amendment D55
    assert "không mù, khám phá" in t.lower()
    assert "## 7. Câu được phép viết trong báo cáo tổng kết" in t
    low = t.lower()
    for banned in ("hiệu quả", "đáng tin cậy", "cohen"):
        assert banned not in low
    # chỉ được nhắc ở dạng phủ định
    assert low.count("llm không mắc lỗi nghĩa") == low.count("cho phép kết luận rằng llm không mắc lỗi nghĩa")
