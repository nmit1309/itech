"""Kiểm demo (4B, mục 4): đi qua 4 trang và cả 40 pha demo bằng Streamlit AppTest, với cấu hình đang có
(mặc định cache_only: true). Dùng sau `python scripts/unpack_demo.py <zip>` trên bản clone, khi Ollama đã tắt.

Kiểm:
- không trang nào có exception hay st.error (lỗi đỏ);
- thanh bên: "AI trên máy: không chạy" (hoặc "sẵn sàng" nếu Ollama đang chạy: báo ra), không có cảnh báo cache lệch;
- mỗi pha demo: ô LLM hiện đúng câu của cache; nguồn đúng (AI: ghi chú AI; câu mẫu sau khi AI trượt: "Câu mẫu tự
  động"); có ghi chú câu đầu/câu cuối do hệ thống tạo; ô "Xem dữ liệu đưa cho AI" đúng payload;
- Home: ô tổng quan; Bối cảnh: ô C1/C2 là câu mẫu tất định có ghi chú (D48); Mô hình: không có ô LLM.
Ghi kết quả ra stdout (và --json <file> nếu cần). Mã thoát: 0 không lỗi, 1 có lỗi.

Chạy: python scripts/check_demo.py [--json outputs/demo_check.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from streamlit.testing.v1 import AppTest  # noqa: E402

from smartcoach.dashboard import text as t  # noqa: E402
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
    if t.LOCAL_DOWN not in side:
        notes.append(f"{where}: thanh bên không báo '{t.LOCAL_DOWN}': {side}")
    warns = [str(w.value) for w in at.sidebar.warning]
    if warns:
        errs.append(f"{where}: cảnh báo ở thanh bên {warns}")


def _expected(b, cfg, kind, key):
    f = build_facts(b, kind, key)
    return f, client.explain(f, cfg)        # cache_only: reads the cache, never builds a client


def check(app_root: Path = ROOT) -> dict:
    cfg = load_config()
    b = load_bundle()
    errs, notes, seen = [], [], {"LLM": 0, "mẫu": 0}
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
            "context_cells_shown": shown_ctx, "seconds": round(time.perf_counter() - t0, 1),
            "errors": errs, "notes": notes, "items": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg = load_config()
    if not cfg.cache_only:
        print("dừng: configs/llm.yaml có cache_only: false; demo kiểm với cache_only: true")
        return 2
    r = check()
    if a.json:
        Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"4 trang, {r['checked']}/{r['demo_possessions']} pha demo kiểm, nguồn {r['sources']}, "
          f"câu mẫu {r['template_items']}, ô bối cảnh có trên trang {r['context_cells_shown']}, {r['seconds']} s")
    for n in r["notes"]:
        print("ghi chú:", n)
    for e in r["errors"]:
        print("LỖI:", e)
    print("không có lỗi" if not r["errors"] else f"{len(r['errors'])} lỗi")
    return 0 if not r["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
