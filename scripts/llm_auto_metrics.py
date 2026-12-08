"""Chỉ số tự động của cache LLM demo (configs/llm_eval_prereg.yaml, mục automatic), KHÁM PHÁ.

Đọc sổ gọi outputs/llm/cost_ledger.jsonl (tag "4B-5 cache") và các mục cache của 43 mục (khóa theo facts +
prompt_sha256 + model), ghi reports/llm/auto_metrics.json (commit được; nguồn của sổ số liệu). Không gọi LLM.
Tỉ lệ ghi theo phần trăm, làm tròn 2 chữ số; thời gian theo giây, 1 chữ số.

Chạy: python scripts/llm_auto_metrics.py
"""

from __future__ import annotations

import collections
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from smartcoach.dashboard.view import load_bundle  # noqa: E402
from smartcoach.llm import cache, client  # noqa: E402
from smartcoach.llm.config import load_config  # noqa: E402
from smartcoach.llm.facts import build_facts  # noqa: E402
from smartcoach.llm.prompt import PROMPT_SHA256  # noqa: E402

TAG = "4B-5 cache"
OUT = ROOT / "reports/llm/auto_metrics.json"


def reason_group(err: str) -> str:
    """Nhóm lỗi validator: phần đầu thông báo, bỏ chi tiết (tên đặc trưng, số từ)."""
    g = re.split(r"[:(]", err, maxsplit=1)[0].strip()
    g = re.sub(r"^nhắc \d+ đặc trưng, tối đa \d+", "nhắc quá 3 đặc trưng", g)
    g = re.sub(r"^nhắc đặc trưng hạng 4–5.*", "nhắc hạng 4–5 mà bỏ hạng 3", g)
    return g


def pct(a: int, n: int) -> float:
    return round(100 * a / n, 2) if n else 0.0


def block(entries):
    n = len(entries)
    first = sum(bool(e["attempts"]) and e["attempts"][0]["validator"]["ok"] for e in entries)
    tmpl = sum(e["source"] == client.SOURCE_TEMPLATE for e in entries)
    retry = sum(len(e["attempts"]) > 1 for e in entries)
    return {"n": n, "first_call_pass": first, "first_call_pass_pct": pct(first, n),
            "template": tmpl, "template_pct": pct(tmpl, n), "refusals": sum(bool(e["refused"]) for e in entries),
            "retry": retry, "retry_pct": pct(retry, n),
            "unknown_numbers": sum(len(a["validator"]["unknown_numbers"]) for e in entries for a in e["attempts"]),
            "median_item_duration_s": round(statistics.median(e["duration_s"] for e in entries), 1)}


def main() -> int:
    cfg = load_config()
    pre = yaml.safe_load((ROOT / "configs/llm_eval_prereg.yaml").read_text(encoding="utf-8"))
    assert pre["frozen"]["prompt_sha256"] == PROMPT_SHA256 == cfg.prompt_sha256
    tuned = set(pre["items"]["tuning_items"])
    b = load_bundle()
    items = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    items += [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]
    got, missing = [], []
    for kind, key in items:
        e = cache.read(cfg.cache_dir, client.key_for(build_facts(b, kind, key), cfg))
        (got.append((kind, key, e)) if e else missing.append(key))
    rows = [r for r in cache.rows(cfg.ledger) if r.get("tag") == TAG]
    ok_rows = [r for r in rows if not r.get("error")]
    reasons = collections.Counter(reason_group(er) for _, _, e in got for a in e["attempts"]
                                  for er in a["validator"]["errors"])
    out = {
        "label": "KHÁM PHÁ",
        "prompt_sha256": PROMPT_SHA256, "model": cfg.model_id,
        "items": len(items), "no_answer": len(missing),
        "requests": len(rows), "failed_requests": len(rows) - len(ok_rows),
        "median_request_duration_s": round(statistics.median(r["duration_s"] for r in ok_rows), 1),
        "total_request_minutes": round(sum(r["duration_s"] for r in ok_rows) / 60, 1),
        "all": block([e for _, _, e in got]),
        "possession": block([e for k, _, e in got if k == "possession"]),
        "possession_not_tuned": block([e for k, x, e in got if k == "possession" and x not in tuned]),
        "context_overview": block([e for k, _, e in got if k != "possession"]),
        "failure_reasons": dict(reasons.most_common()),
        "failed_attempts": sum(not a["validator"]["ok"] for _, _, e in got for a in e["attempts"]),
        "template_items": sorted(x for _, x, e in got if e["source"] == client.SOURCE_TEMPLATE),
        "stop_rule_template_pct_gt": 10,
        "stop_rule_triggered": pct(sum(e["source"] == client.SOURCE_TEMPLATE for _, _, e in got), len(items)) > 10,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if not missing else 3


if __name__ == "__main__":
    sys.exit(main())
