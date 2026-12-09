"""Tính điểm chấm câu giải thích (configs/llm_eval_prereg.yaml, mục human_rating và amendments), KHÁM PHÁ.

Hai bước, theo thứ tự (D55: kết quả mù ghi xong trước khi mở khóa):
  python scripts/llm_eval_score.py blind     # không đọc private/key.csv
  python scripts/llm_eval_score.py unblind   # đọc key.csv và self_declaration.csv; cần bước blind đã ghi

Đầu vào (gitignore, outputs/llm_eval/): ratings_submitted_20261209.xlsx (sheet "rating_A (1)" của A, "Rating B" của B),
rating_A.csv, rating_B.csv (gói gốc đã phát). File xlsx do một trình xem xuất ra: chữ facts và explanation bị cắt ở
300 ký tự (cuối có "…") và xuống dòng thành dấu cách, nên chỉ lấy điểm và ghi chú từ xlsx; chữ lấy từ gói gốc theo
item_id. Đọc xlsx bằng thư viện chuẩn (zipfile + XML), không cần openpyxl.

Đầu ra:
  outputs/llm_eval/ratings_A_final.csv, ratings_B_final.csv (gitignore; item_id, 3 cột điểm, ghi_chu)
  reports/llm/llm_eval_scores.json (commit được; nguồn của sổ số liệu; không có possession_id)

D56: hai phiếu trùng nhau hoàn toàn nên không độc lập; báo như một phiếu đồng thuận (n = 30), không tính kappa hay
chỉ số đồng thuận nào giữa A và B.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

EVAL = ROOT / "outputs/llm_eval"
XLSX = EVAL / "ratings_submitted_20261209.xlsx"
SHEETS = {"A": "rating_A (1)", "B": "Rating B"}
KEY = EVAL / "private/key.csv"
SELF_DECL = EVAL / "self_declaration.csv"
PREREG = ROOT / "configs/llm_eval_prereg.yaml"
OUT = ROOT / "reports/llm/llm_eval_scores.json"

CRITERIA = ["dung_facts", "de_hieu", "khong_noi_qua"]
SCORE_COLS = [f"score_{c}" for c in CRITERIA]
FINAL_COLS = ["item_id", *SCORE_COLS, "ghi_chu"]
JUNK = "Long cells are shortened"
TRUNC_CHARS = 300
ELLIPSIS = "…"
ITEM_SALT = "llm-eval-v1-item"
# cấu trúc mà 8 ghi chú nhắc tới; đếm số lần xuất hiện trong câu hiển thị (mô tả, không phải tiêu chí chấm)
REPEAT = re.compile(r"làm (?:tăng|giảm) khả năng model chọn lớp này")
# chủ đề ghi chú: gom theo cụm chữ (thứ tự là ưu tiên); ghi chú không khớp chủ đề nào thành "khác"
NOTE_THEMES = [("lặp cấu trúc 'làm tăng/giảm khả năng model chọn lớp này'", re.compile(r"lặp cấu trúc"))]
M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_xlsx(path: Path) -> Dict[str, List[Dict[str, str]]]:
    """Mọi sheet: danh sách dòng không rỗng, dạng {chữ cột: chuỗi}; giá trị số giữ dạng chuỗi như trong file."""
    z = zipfile.ZipFile(path)
    shared = [''.join(t.text or '' for t in si.iter(M + "t"))
              for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(M + "si")]
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    out = {}
    for s in ET.fromstring(z.read("xl/workbook.xml")).find(M + "sheets"):
        target = rels[s.get(R + "id")].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for r in ET.fromstring(z.read(target)).iter(M + "row"):
            d = {}
            for c in r.findall(M + "c"):
                col = re.match(r"[A-Z]+", c.get("r")).group()
                if c.get("t") == "inlineStr":
                    d[col] = ''.join(t.text or '' for t in c.iter(M + "t"))
                    continue
                v = c.find(M + "v")
                if v is None:
                    continue
                d[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
                d[col + "_numeric"] = c.get("t") != "s"
            if any(v for k, v in d.items() if not k.endswith("_numeric")):
                rows.append(d)
        out[s.get("name")] = rows
    return out


def norm_item_id(raw: str) -> str:
    """item_id là 8 ký tự hex; id toàn chữ số bị trình xem đổi thành số ('85983433.0', '8.5983433E7')."""
    if re.fullmatch(r"[0-9a-f]{8}", raw):
        return raw
    if re.fullmatch(r"\d+(?:\.0+)?|\d(?:\.\d+)?E\+?\d+", raw):
        v = float(raw)
        if v != int(v) or int(v) >= 10 ** 8:
            raise ValueError(f"item_id kiểu số không khôi phục được: {raw!r}")
        return "%08d" % int(v)
    raise ValueError(f"item_id lạ: {raw!r}")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def flat(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\n", " ")


def dist(scores: List[int]) -> Dict[str, int]:
    c = collections.Counter(scores)
    return {str(k): c.get(k, 0) for k in (1, 2, 3)}


def summary(scores: List[int]) -> dict:
    n = len(scores)
    return {"n": n, "dist": dist(scores), "mean": round(sum(scores) / n, 2) if n else None,
            "n_3": scores.count(3), "pct_3": round(100 * scores.count(3) / n, 2) if n else None}


# ---------------------------------------------------------------- bước mù
def blind() -> int:
    prereg = yaml.safe_load(PREREG.read_text(encoding="utf-8"))
    sample = prereg["human_rating"]["sample"]
    prereg_ids = {hashlib.sha256((pid + ITEM_SALT).encode()).hexdigest()[:8] for pid in sample}
    header = dict(zip("ABCDEFG", ["item_id", "facts", "explanation", *SCORE_COLS, "ghi_chu"]))
    book = read_xlsx(XLSX)
    problems: List[str] = []
    integ: dict = {"xlsx": XLSX.relative_to(ROOT).as_posix(), "xlsx_sha256": sha256(XLSX),
                   "truncate_chars": TRUNC_CHARS, "sheets": {}}
    final: Dict[str, Dict[str, dict]] = {}
    for rater, sheet in SHEETS.items():
        rows = book[sheet]
        head = {k: v for k, v in rows[0].items() if not k.endswith("_numeric")}
        if head != header:
            problems.append(f"{sheet}: tiêu đề cột khác gói: {head}")
        body = rows[1:]
        junk = [r for r in body if r.get("A") == JUNK]
        body = [r for r in body if r.get("A") != JUNK]
        pack_rows = read_csv(EVAL / f"rating_{rater}.csv")
        pack = {r["item_id"]: r for r in pack_rows}
        numeric_ids, mism, trunc, blanks, bad = [], [], {"facts": 0, "explanation": 0}, 0, []
        got: Dict[str, dict] = {}
        for r in body:
            iid = norm_item_id(r["A"])
            if iid != r["A"]:
                numeric_ids.append({"cell_value": r["A"], "item_id": iid})
            if iid in got:
                problems.append(f"{sheet}: item_id lặp {iid}")
            o = pack.get(iid)
            if o is None:
                problems.append(f"{sheet}: item_id {iid} không có trong gói gốc")
                continue
            for col, k in (("B", "facts"), ("C", "explanation")):
                x = r.get(col, "")
                full = flat(o[k])
                if x.endswith(ELLIPSIS) and len(full) > TRUNC_CHARS:
                    trunc[k] += 1
                    ok = x[:-1] == full[:TRUNC_CHARS]
                else:
                    ok = x == full
                if not ok:
                    mism.append(f"{iid}:{k}")
            scores = {}
            for col, k in zip("DEF", SCORE_COLS):
                v = r.get(col)
                if v is None or str(v).strip() == "":
                    blanks += 1
                    continue
                f = float(v)
                if f not in (1.0, 2.0, 3.0):
                    bad.append(f"{iid}:{k}={v}")
                    continue
                scores[k] = int(f)
            got[iid] = {"item_id": iid, **scores, "ghi_chu": (r.get("G") or "").strip()}
        ids = set(got)
        sh = {"sheet": sheet, "rows": len(body), "junk_rows_dropped": len(junk),
              "unique_item_ids": len(ids), "same_ids_as_pack": ids == set(pack),
              "same_ids_as_prereg_sample": ids == prereg_ids, "numeric_item_id_cells": numeric_ids,
              "truncated": trunc, "complete_explanations": len(body) - trunc["explanation"],
              "text_mismatches": len(mism), "blank_scores": blanks, "out_of_range_scores": len(bad),
              "nonempty_notes": sum(bool(v["ghi_chu"]) for v in got.values())}
        if not (sh["same_ids_as_pack"] and sh["same_ids_as_prereg_sample"] and len(body) == len(sample)):
            problems.append(f"{sheet}: tập item_id không khớp gói hoặc prereg")
        if mism or blanks or bad:
            problems.append(f"{sheet}: lệch chữ {mism[:5]}, ô trống {blanks}, điểm ngoài 1–3 {bad[:5]}")
        integ["sheets"][rater] = sh
        # thứ tự dòng của gói gốc
        final[rater] = {o["item_id"]: got[o["item_id"]] for o in pack_rows if o["item_id"] in got}
    if problems:
        print("DỪNG, kiểm toàn vẹn không đạt:")
        print("\n".join(problems))
        return 2

    integ["final_csv"] = {}
    for rater, rows in final.items():
        p = EVAL / f"ratings_{rater}_final.csv"
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(FINAL_COLS)
            for v in rows.values():
                w.writerow([v["item_id"], *[v[k] for k in SCORE_COLS], v["ghi_chu"]])
        integ["final_csv"][rater] = {"file": p.relative_to(ROOT).as_posix(), "sha256": sha256(p)}

    # hai phiếu có độc lập không (D56): đếm mục trùng, không tính chỉ số đồng thuận
    a, b = final["A"], final["B"]
    same = {k: sum(a[i][k] == b[i][k] for i in a) for k in SCORE_COLS}
    same_all = sum(all(a[i][k] == b[i][k] for k in SCORE_COLS) for i in a)
    same_notes = sum(a[i]["ghi_chu"] == b[i]["ghi_chu"] for i in a if a[i]["ghi_chu"] or b[i]["ghi_chu"])
    identical = same_all == len(a) and all(a[i]["ghi_chu"] == b[i]["ghi_chu"] for i in a)
    ident = {"items": len(a), "items_same_all_three_scores": same_all, "items_same_by_criterion": same,
             "nonempty_notes_A": integ["sheets"]["A"]["nonempty_notes"],
             "nonempty_notes_B": integ["sheets"]["B"]["nonempty_notes"],
             "notes_same_text": same_notes, "identical": identical,
             "row_order_differs": list(final["A"]) != list(final["B"]),
             "agreement_statistics": "không tính (D56: hai phiếu không độc lập)"}
    if not identical:
        print("DỪNG: hai phiếu không trùng nhau; cách tính đồng thuận phải theo prereg, cần người duyệt quyết định")
        return 2

    pack = {r["item_id"]: r for r in read_csv(EVAL / "rating_A.csv")}
    cons = a   # phiếu đồng thuận (A = B)
    crit = {}
    for c, k in zip(CRITERIA, SCORE_COLS):
        s = [v[k] for v in cons.values()]
        crit[c] = summary(s)
        # quy tắc prereg (kappa_rule) trên 60 điểm của hai người; ở đây A = B nên bằng tỉ lệ trên 30 mục
        top = max(collections.Counter(s).values())
        crit[c]["kappa_rule_modal_pct"] = round(100 * top / len(s), 2)
        crit[c]["kappa_rule_triggered"] = top / len(s) > 0.8

    def pclass(iid: str) -> str:
        first = pack[iid]["facts"].splitlines()[0]
        return first.split(":", 1)[1].strip().split(" (")[0]

    by_class = collections.defaultdict(list)
    for iid in cons:
        by_class[pclass(iid)].append(iid)
    by_class_out = {cl: {"n": len(ids), **{c: summary([cons[i][k] for i in ids])
                                         for c, k in zip(CRITERIA, SCORE_COLS)}}
                    for cl, ids in sorted(by_class.items(), key=lambda kv: (-len(kv[1]), kv[0]))}

    notes = {i: v["ghi_chu"] for i, v in cons.items() if v["ghi_chu"]}
    themes = collections.OrderedDict()
    for iid, txt in notes.items():
        name = next((n for n, rx in NOTE_THEMES if rx.search(txt)), "khác")
        themes.setdefault(name, []).append(iid)
    de2 = [i for i, v in cons.items() if v["score_de_hieu"] == 2]
    reps = {i: len(REPEAT.findall(pack[i]["explanation"])) for i in cons}
    rep3 = [i for i in cons if reps[i] >= 3]
    hv_expl = [i for i in cons if "hậu vệ" in pack[i]["explanation"]]
    hv_facts = [i for i in cons if "hậu vệ" in pack[i]["facts"]]
    note_texts = collections.Counter(notes.values())

    result = {
        "label": "KHÁM PHÁ",
        "prereg": "configs/llm_eval_prereg.yaml (88bde85), amendments D54, D54-overview, D55",
        "deviation": "D56",
        "integrity": integ,
        "independence": ident,
        "blind": {
            "n": len(cons),
            "criteria": crit,
            "by_class": by_class_out,
            "notes": {"n": len(notes), "distinct_texts": len(note_texts),
                      "themes": [{"theme": n, "n": len(ids), "examples": ids[:3]} for n, ids in themes.items()],
                      "on_de_hieu_2": sum(i in de2 for i in notes), "de_hieu_2_without_note": sum(i not in notes for i in de2),
                      "example_text": next(iter(note_texts))},
            "repeated_structure": {"pattern": REPEAT.pattern,
                                   "items_with_3_or_more": len(rep3),
                                   "of_which_de_hieu_2": sum(i in de2 for i in rep3),
                                   "of_which_de_hieu_3": sum(i not in de2 for i in rep3),
                                   "de_hieu_2_with_fewer_than_3": sum(reps[i] < 3 for i in de2),
                                   "count_distribution": {str(k): v for k, v in sorted(collections.Counter(reps.values()).items())}},
            "hau_ve": {"facts_with_term": len(hv_facts), "explanations_with_term": len(hv_expl),
                       "explanations_with_term_scores": {c: dist([cons[i][k] for i in hv_expl])
                                                          for c, k in zip(CRITERIA, SCORE_COLS)}},
            "item_ids_de_hieu_2": sorted(de2),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and "unblinded" in json.loads(OUT.read_text(encoding="utf-8")):
        print(f"DỪNG: {OUT.relative_to(ROOT)} đã có phần unblinded; bước mù không ghi đè")
        return 2
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("integrity", "independence")}, ensure_ascii=False, indent=1))
    print(json.dumps(result["blind"], ensure_ascii=False, indent=1))
    print(f"ghi {OUT.relative_to(ROOT)}")
    return 0


# ---------------------------------------------------------------- bước mở khóa
def declared(row: Dict[str, str]) -> str:
    """Bản tự khai nộp theo 3 kênh (auto_metrics, demo_check, thẻ nguồn) thay cho một cột da_xem_nguon (D57)."""
    vals = [row[k].strip().lower() for k in ("da_xem_auto_metrics", "da_xem_demo_check", "de_y_the_nguon_dashboard")]
    if any(v in ("co", "có") for v in vals):
        return "có"
    if all(v in ("khong", "không") for v in vals):
        return "không"
    return "không rõ"


def unblind() -> int:
    if not OUT.exists():
        print("DỪNG: chưa có kết quả bước mù")
        return 2
    res = json.loads(OUT.read_text(encoding="utf-8"))
    decl_rows = read_csv(SELF_DECL)
    decl = {r["nguoi_cham"].strip(): r for r in decl_rows}
    if set(decl) != {"A", "B"}:
        print("DỪNG: chưa đủ hai bản tự khai")
        return 2
    cons = {r["item_id"]: r for r in read_csv(EVAL / "ratings_A_final.csv")}
    if sha256(EVAL / "ratings_A_final.csv") != res["integrity"]["final_csv"]["A"]["sha256"]:
        print("DỪNG: ratings_A_final.csv khác bản đã ghi ở bước mù")
        return 2
    key = {r["item_id"]: r for r in read_csv(KEY)}
    sample = yaml.safe_load(PREREG.read_text(encoding="utf-8"))["human_rating"]["sample"]
    pack = {r["item_id"]: r for r in read_csv(EVAL / "rating_A.csv")}
    src = {i: ("AI" if key[i]["source"] == "LLM" else "câu mẫu") for i in cons}
    groups = {g: [i for i in cons if src[i] == g] for g in ("AI", "câu mẫu")}
    by_source = {g: {"n": len(ids), **{c: summary([int(cons[i][k]) for i in ids])
                                       for c, k in zip(CRITERIA, SCORE_COLS)}} for g, ids in groups.items()}
    de2 = res["blind"]["item_ids_de_hieu_2"]
    hv = [i for i in cons if "hậu vệ" in pack[i]["explanation"]]
    rep3 = [i for i in cons if len(REPEAT.findall(pack[i]["explanation"])) >= 3]
    res["unblinded"] = {
        "label": "KHÔNG MÙ, khám phá (D55); n câu mẫu quá nhỏ, không kiểm định",
        "key_sha256": sha256(KEY),
        "key_ids_match": set(key) == set(cons),
        "key_possessions_match_prereg_sample": {key[i]["possession_id"] for i in cons} == set(sample),
        "self_declaration": {r: {"da_xem_nguon": declared(decl[r]),
                                 "da_xem_auto_metrics": decl[r]["da_xem_auto_metrics"],
                                 "da_xem_demo_check": decl[r]["da_xem_demo_check"],
                                 "de_y_the_nguon_dashboard": decl[r]["de_y_the_nguon_dashboard"]} for r in ("A", "B")},
        "self_declaration_sha256": sha256(SELF_DECL),
        "by_source": by_source,
        "de_hieu_2_by_source": {g: sum(src[i] == g for i in de2) for g in groups},
        "repeat3_by_source": {g: sum(src[i] == g for i in rep3) for g in groups},
        "hau_ve_explanations_by_source": {g: sum(src[i] == g for i in hv) for g in groups},
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["unblinded"], ensure_ascii=False, indent=1))
    print(f"ghi {OUT.relative_to(ROOT)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["blind", "unblind"])
    a = ap.parse_args(argv)
    return blind() if a.step == "blind" else unblind()


if __name__ == "__main__":
    sys.exit(main())
