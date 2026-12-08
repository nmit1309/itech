"""4B-4f: chạy thử LLM thật trên 5 pha của D1 (mỗi lớp được model phân loại một pha nếu được) để duyệt giọng văn.

Thứ tự D1: sha256(possession_id + "stage4-demo-v1") tăng dần (như khi chọn tập demo); lấy lần lượt pha đầu tiên
của mỗi lớp, rồi bù bằng các pha kế tiếp nếu chưa đủ 5. Cache thử ghi vào outputs/llm/trial_cache (không phải cache
demo: prompt v1 chưa đóng băng); mọi lần gọi được cộng vào sổ chi phí chung outputs/llm/cost_ledger.jsonl.

Nhà cung cấp và model theo configs/llm.yaml (D43, D44, D45). Với Ollama, --model <tag> chọn một ứng viên trong
ollama.candidates (tên và digest) khi model chưa chốt. Facts gửi đi không có nhãn người.
Lỗi tạm thời: mỗi pha gọi lại tối đa max_retries_per_item lần; hai pha liên tiếp không có câu trả lời thì dừng cả
lượt chạy. Mọi lượt gửi đi (kể cả lỗi) nằm trong sổ gọi và được đếm vào daily_request_limit.

Chạy: python scripts/llm_trial.py [--n 5] [--model qwen3:8b]   (Ollama đang chạy trên máy; Gemini/Anthropic cần
GEMINI_API_KEY / ANTHROPIC_API_KEY trong biến môi trường hoặc .streamlit/secrets.toml).
Ghi outputs/llm/trial_4b4f.json, hoặc outputs/llm/trial_4b4f_<tag>.json khi có --model (":" và "/" đổi thành "_").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# stdout chuyển ra file trên Windows mặc định cp1252: in tiếng Việt sẽ lỗi
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.dashboard.view import load_bundle, prediction  # noqa: E402
from smartcoach.llm import cache, client  # noqa: E402
from smartcoach.llm.config import api_key, load_config, with_candidate  # noqa: E402
from smartcoach.llm.facts import build_facts, facts_json, payload_json  # noqa: E402
from smartcoach.llm.prompt import PROMPT_SHA256  # noqa: E402


STOP_AFTER_NO_ANSWER = 2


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
    ap.add_argument("--model", default=None, help="ứng viên Ollama trong ollama.candidates của configs/llm.yaml")
    args = ap.parse_args()
    cfg = load_config(cache_dir=str(ROOT / "outputs/llm/trial_cache"), cache_only=False)
    if args.model:
        cfg = with_candidate(cfg, args.model)
    b = load_bundle()
    key = api_key(client.api_key_env(cfg))
    print(f"provider {cfg.provider}, model {cfg.model_id if cfg.model else '(trống)'}")
    before = cache.spent_usd(cfg.ledger)
    sent_before = cache.rows(cfg.ledger)
    report, no_answer, streak, stopped = [], [], 0, None
    for pid in pick(b, args.n):
        f = build_facts(b, "possession", pid)
        try:
            out = client.explain(f, cfg, make_llm=lambda: client.make_llm(cfg, key), tag="4B-4f")
        except (client.DailyLimitReached, client.BudgetExceeded) as e:
            stopped = f"{type(e).__name__}: {e}"
            print(f"dừng: {e}. Chạy lại sau để tiếp tục từ trial_cache.")
            break
        except client.NoAnswer as e:
            no_answer.append({"possession_id": pid, "error": str(e)})
            streak += 1
            print(f"{pid}: không có câu trả lời ({e})")
            if streak >= STOP_AFTER_NO_ANSWER:
                stopped = f"{streak} pha liên tiếp không có câu trả lời"
                print(f"dừng: {stopped}.")
                break
            continue
        streak = 0
        report.append({"possession_id": pid, "facts": json.loads(facts_json(f)), **{k: out.get(k) for k in
                       ("text", "part", "source", "shown_source", "validator", "attempts", "refused", "retried",
                        "duration_s", "input_tokens", "output_tokens")}})
        print("=" * 100)
        print(f"{pid}  nguồn: {out['shown_source']}")
        print(payload_json(f))
        for i, a in enumerate(out["attempts"], 1):
            print(f"--- lần {i}: in {a['input_tokens']} / out {a['output_tokens']} / thinking "
                  f"{a.get('thinking_tokens', 0)} token, {a.get('duration_s')} s, {a['cost_usd']:.4f} USD, "
                  f"stop {a['stop_reason']}, "
                  f"từ chối {a.get('refusal')}, validator {a['validator']}")
            print(a["text"])
        print(f"--- hiển thị ({out['source']}):\n{out['text']}")
    spent = cache.spent_usd(cfg.ledger)
    print("=" * 100)
    print(f"chi phí lượt này: {spent - before:.4f} USD; cộng dồn 4B: {spent:.4f} / {cfg.cost_cap_usd} USD")
    suffix = "_" + args.model.replace(":", "_").replace("/", "_") if args.model else ""
    out_path = ROOT / f"outputs/llm/trial_4b4f{suffix}.json"
    sent = cache.rows(cfg.ledger)[len(sent_before):]
    print(f"từ chối: {sum(r['refused'] for r in report)}/{len(report)}; không có câu trả lời: {len(no_answer)}; "
          f"request đã gửi lượt này (kể cả lỗi): {len(sent)}")
    out_path.write_text(json.dumps({"provider": cfg.provider, "model": cfg.model, "model_digest": cfg.model_digest,
                                    "seed": cfg.seed, "num_gpu": cfg.num_gpu, "num_ctx": cfg.num_ctx,
                                    "think": cfg.think, "effort": cfg.effort,
                                    "temperature": cfg.temperature, "thinking_level": cfg.thinking_level,
                                    "thinking_budget": cfg.thinking_budget, "prompt_version": cfg.prompt_version, "prompt_sha256": PROMPT_SHA256,
                                    "refused": sum(r["refused"] for r in report),
                                    "spent_this_run_usd": spent - before, "spent_total_usd": spent,
                                    "requests_sent": len(sent),
                                    "failed_requests": [r for r in sent if r.get("error")],
                                    "no_answer": no_answer, "stopped": stopped, "items": report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ghi {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
