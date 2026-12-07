"""4B-5: sinh sẵn cache LLM cho dashboard: 40 pha demo + ô bối cảnh C1, C2 + Tổng quan (43 mục).

Chạy tiếp được: mỗi mục được ghi vào cache ngay khi xong (ghi tạm rồi đổi tên), mục đã có cache thì bỏ qua và không
gọi API. Bị ngắt (Ctrl+C, lỗi mạng, hết lượt trong ngày, chạm trần chi phí) thì chạy lại đúng lệnh này vào hôm sau.
Giới hạn: daily_request_limit (đếm mọi lượt gửi đi, kể cả lỗi), max_retries_per_item, cost_cap_usd trong
configs/llm.yaml. Hai mục liên tiếp không có câu trả lời (lỗi tạm thời còn sau lần gọi lại): dừng cả lượt chạy.

Thứ tự của plan (docs/stage4_plan.md mục 4): prompt v1 và model đóng băng, configs/llm_eval_prereg.yaml đã commit,
rồi mới chạy script này. Script từ chối chạy khi file prereg chưa được git theo dõi.

Chạy: python scripts/build_llm_cache.py [--dry-run]   (provider: ollama: Ollama đang chạy trên máy, model và
model_digest đã chốt trong configs/llm.yaml (D45); Gemini/Anthropic cần khóa trong biến môi trường hoặc
.streamlit/secrets.toml; ghi vào cache_dir của configs/llm.yaml, gitignore)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# stdout chuyển ra file trên Windows mặc định cp1252: in tiếng Việt sẽ lỗi
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "src"))

from smartcoach.dashboard.view import load_bundle  # noqa: E402
from smartcoach.llm import cache, client  # noqa: E402
from smartcoach.llm.config import api_key, load_config  # noqa: E402
from smartcoach.llm.facts import build_facts, cache_key  # noqa: E402

PREREG = "configs/llm_eval_prereg.yaml"
STOP_AFTER_NO_ANSWER = 2


def items(b):
    out = [("possession", p) for p in b.possessions.loc[b.possessions["in_demo"], "possession_id"]]
    return out + [("context_cell", "C1"), ("context_cell", "C2"), ("overview", "overview")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="chỉ đếm mục đã có / còn thiếu, không gọi API")
    args = ap.parse_args(argv)
    cfg = load_config(cache_only=False)
    b = load_bundle()
    todo = [(k, x, build_facts(b, k, x)) for k, x in items(b)]
    missing = [(k, x, f) for k, x, f in todo
               if cache.read(cfg.cache_dir, cache_key(f, cfg.prompt_version, cfg.provider, cfg.model_id)) is None]
    print(f"provider {cfg.provider}, model {cfg.model_id if cfg.model else '(trống)'}: {len(todo)} mục, "
          f"đã có cache {len(todo) - len(missing)}, còn {len(missing)}")
    if args.dry_run or not missing:
        return 0
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", PREREG], cwd=ROOT, capture_output=True)
    if tracked.returncode != 0:
        print(f"từ chối: {PREREG} chưa được commit (plan: prereg trước khi sinh cache)")
        return 2
    key = api_key(client.api_key_env(cfg))
    done = refused = fallback = streak = no_answer = 0
    try:
        for kind, k, f in missing:
            try:
                out = client.explain(f, cfg, make_llm=lambda: client.make_llm(cfg, key), tag="4B-5 cache")
            except client.NoAnswer as e:
                no_answer += 1
                streak += 1
                print(f"{kind} {k}: không có câu trả lời ({e})", flush=True)
                if streak >= STOP_AFTER_NO_ANSWER:
                    print(f"dừng: {streak} mục liên tiếp không có câu trả lời. Chạy lại lệnh này sau.")
                    return 4
                continue
            streak = 0
            done += 1
            refused += bool(out.get("refused"))
            fallback += out["source"] == client.SOURCE_TEMPLATE
            print(f"[{done}/{len(missing)}] {kind} {k}: {out['source']}"
                  + (f" (từ chối: {out['refusal']})" if out.get("refused") else ""), flush=True)
    except (client.DailyLimitReached, client.BudgetExceeded) as e:
        print(f"dừng: {e}. Chạy lại lệnh này sau để tiếp tục từ cache.")
        return 3
    except KeyboardInterrupt:
        print("bị ngắt; các mục đã xong nằm trong cache, chạy lại để tiếp tục.")
        return 130
    finally:
        print(f"lượt này: {done} mục (câu mẫu {fallback}, trong đó từ chối {refused}), không có câu trả lời "
              f"{no_answer}; "
              f"sổ gọi: {cache.spent_usd(cfg.ledger):.4f} USD")
    return 0


if __name__ == "__main__":
    sys.exit(main())
