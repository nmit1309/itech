"""4B-4f: chạy thử LLM thật trên 5 pha của D1 (mỗi lớp được model phân loại một pha nếu được) để duyệt giọng văn.

Thứ tự D1: sha256(possession_id + "stage4-demo-v1") tăng dần (như khi chọn tập demo); lấy lần lượt pha đầu tiên
của mỗi lớp, rồi bù bằng các pha kế tiếp nếu chưa đủ 5. Cache thử ghi vào outputs/llm/trial_cache (không phải cache
demo: prompt v1 chưa đóng băng); mọi lần gọi được cộng vào sổ chi phí chung outputs/llm/cost_ledger.jsonl.

Chạy: python scripts/llm_trial.py [--n 5]   (cần ANTHROPIC_API_KEY hoặc .streamlit/secrets.toml)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.dashboard.view import load_bundle, prediction  # noqa: E402
from smartcoach.llm import cache, client  # noqa: E402
from smartcoach.llm.config import load_config  # noqa: E402
from smartcoach.llm.facts import build_facts, facts_json  # noqa: E402


def api_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return None
    p = ROOT / ".streamlit" / "secrets.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")).get("ANTHROPIC_API_KEY") if p.exists() else None


def pick(b, n):
    d1 = b.possessions[b.possessions["demo_group"] == "D1"].copy()
    d1["h"] = [hashlib.sha256((p + "stage4-demo-v1").encode()).hexdigest() for p in d1["possession_id"]]
    d1 = d1.sort_values("h")
    d1["pred"] = [prediction(r)["pred5"] for _, r in d1.iterrows()]
    chosen, seen = [], set()
    for _, r in d1.iterrows():
        if r["pred"] not in seen:
            chosen.append(r["possession_id"])
            seen.add(r["pred"])
    chosen += [p for p in d1["possession_id"] if p not in chosen]
    return chosen[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(cache_dir=str(ROOT / "outputs/llm/trial_cache"), cache_only=False)
    b = load_bundle()
    key = api_key()
    before = cache.spent_usd(cfg.ledger)
    report = []
    for pid in pick(b, args.n):
        f = build_facts(b, "possession", pid)
        out = client.explain(f, cfg, make_llm=lambda: client.AnthropicLLM(cfg, key), tag="4B-4f")
        report.append({"possession_id": pid, "facts": json.loads(facts_json(f)), **{k: out[k] for k in
                       ("text", "source", "shown_source", "validator", "attempts")}})
        print("=" * 100)
        print(f"{pid}  nguồn: {out['shown_source']}")
        print(facts_json(f))
        for i, a in enumerate(out["attempts"], 1):
            print(f"--- lần {i}: in {a['input_tokens']} / out {a['output_tokens']} token, "
                  f"{a['cost_usd']:.4f} USD, stop {a['stop_reason']}, validator {a['validator']}")
            print(a["text"])
        print(f"--- hiển thị ({out['source']}):\n{out['text']}")
    spent = cache.spent_usd(cfg.ledger)
    print("=" * 100)
    print(f"chi phí lượt này: {spent - before:.4f} USD; cộng dồn 4B: {spent:.4f} / {cfg.cost_cap_usd} USD")
    out_path = ROOT / "outputs/llm/trial_4b4f.json"
    out_path.write_text(json.dumps({"model": cfg.model, "effort": cfg.effort, "prompt_version": cfg.prompt_version,
                                    "spent_this_run_usd": spent - before, "spent_total_usd": spent,
                                    "items": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ghi {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
