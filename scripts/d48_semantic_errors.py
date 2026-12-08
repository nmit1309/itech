"""Sinh reports/llm/d48_semantic_errors.json (nguồn số của mục D48 trong reports/4b_llm_auto_metrics.md).

Đọc 43 mục của cache demo đã chốt (cùng danh sách với scripts/build_llm_cache.py), dựng lại facts từ bundle, kiểm
facts của mỗi mục cache trùng facts dựng lại, rồi kiểm nghĩa câu AI của hai ô bối cảnh (src/smartcoach/llm/
semantic_check.py). Không gọi LLM. Thiếu mục cache hay lệch facts thì dừng (mã 2), không ghi gì.

Chạy: python scripts/d48_semantic_errors.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.dashboard.view import load_bundle  # noqa: E402
from smartcoach.llm import cache, client  # noqa: E402
from smartcoach.llm import semantic_check as sc  # noqa: E402
from smartcoach.llm.config import load_config  # noqa: E402
from smartcoach.llm.facts import build_facts, facts_json  # noqa: E402

OUT = ROOT / "reports" / "llm" / "d48_semantic_errors.json"


def items(b):
    """Same list as scripts/build_llm_cache.py items(): 40 demo possessions, C1, C2, overview."""
    out = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    return out + [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]


def main(argv=None) -> int:
    cfg = load_config()
    b = load_bundle()
    by_kind, cells, problems = {}, {}, []
    lst = items(b)
    for kind, key in lst:
        f = build_facts(b, kind, key)
        e = cache.read(Path(cfg.cache_dir), client.key_for(f, cfg))
        if e is None or not client.entry_matches(e, cfg):
            problems.append(f"{kind} {key}: không có mục cache khớp prompt/model")
            continue
        if e.get("facts") != facts_json(f):
            problems.append(f"{kind} {key}: facts trong cache khác facts dựng lại từ bundle")
            continue
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if kind == "context_cell":
            if e.get("source") != client.SOURCE_LLM:
                problems.append(f"{key}: mục cache không phải câu AI")
                continue
            c = sc.check_context(e["text"], f)
            c["validator_ok"] = bool(e.get("validator", {}).get("ok"))
            cells[key] = c
    if problems:
        for p in problems:
            print("dừng:", p)
        return 2
    identity = {"prompt_sha256": client.PROMPT_SHA256, "provider": cfg.provider, "model": cfg.model,
                "model_digest": cfg.model_digest}
    res = sc.summarize(len(lst), by_kind, cells, identity)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")   # LF, as in git
    print(f"{res['items_total']} mục, kiểm nghĩa {res['items_checked']} ô bối cảnh, sai nghĩa {res['semantic_errors']}: "
          f"{res['items_with_errors']}")
    for k, c in cells.items():
        for e in c["errors"]:
            r = next(r for r in c["rows"] if r["tactic"] == e["tactic"])
            print(f"  {k} {e['tactic']}: {e['check']} (facts {r['facts_diff_pp']}, passed {r['facts_passed']}; "
                  f"AI {r['ai_diff_pp']}, nói đạt {r['ai_says_passed']})")
    print(f"ghi {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
