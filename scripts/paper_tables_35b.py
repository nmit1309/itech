"""
Phase 3.5b part C: paper tables from the committed metric files (no model, no hand label read).

Writes paper/tables/table_human_eval.md and paper/tables/table_label_audit.md, each with its source files
and commit. Usage: python scripts/paper_tables_35b.py [--metrics-dir reports/3.5b/metrics]
(default outputs/3.5b/metrics; reports/3.5b/metrics is the committed byte copy, sha256 in copied_sha256.txt).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "outputs/3.5b/metrics"
ORDER = ["M1_majority", "M2_xgboost_T_only", "M3_weak_rule", "M4_xgboost_all21", "M5_xgboost_noncircular7",
         "M6_lstm_resample32_h64_e40"]
EXPL = ["X_xgboost_circular14", "X_lstm_raw_h64_e40"]
REF = ["B_suggested_tactic", "B_majority_Emain"]
NOTE9 = "Bootstrap theo trận: **9 cluster** (9 trận của E-main), 2000 lần, seed 20261111, percentile 95%. Với 9 cluster, CI theo trận có thể hẹp hơn thực tế."


def f(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def model_rows(met, summ, models, subset="E-main"):
    out = ["| Model | seed | macro-F1 | CI theo trận | CI theo possession | acc | bal. acc | F1 PnR | F1 iso | F1 motion | F1 FB | đoán ambiguous |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        g = met[(met["model"] == m) & (met["subset"] == subset)].sort_values("seed")
        for _, r in g.iterrows():
            seed = "—" if pd.isna(r["seed"]) else int(r["seed"])
            out.append(f"| {m} | {seed} | {f(r['macro_f1'])} | [{f(r['macro_f1_ci_game_lo'])}, {f(r['macro_f1_ci_game_hi'])}] "
                       f"| [{f(r['macro_f1_ci_possession_lo'])}, {f(r['macro_f1_ci_possession_hi'])}] | {f(r['accuracy'])} "
                       f"| {f(r['balanced_accuracy'])} | {f(r['f1_pick_and_roll'])} | {f(r['f1_isolation'])} "
                       f"| {f(r['f1_motion_offense'])} | {f(r['f1_fast_break'])} | {int(r['n_pred_outside'])} |")
        s = summ[(summ["model"] == m) & (summ["subset"] == subset)].iloc[0]
        if s["n_seeds"] > 1:
            out.append(f"| **{m}** | mean ± sd | **{f(s['macro_f1_mean'])} ± {f(s['macro_f1_sd'])}** | | | "
                       f"{f(s['accuracy_mean'])} | {f(s['balanced_accuracy_mean'])} | | | | | |")
    return "\n".join(out)


SHOW = {"E-careful": "E-annA", "E-fast": "E-annB"}   # Sửa đổi 3: display names; locked files keep old keys


def main() -> int:
    global M
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-dir", default=str(M))
    ap.add_argument("--out-dir", default=str(ROOT / "paper/tables"),
                    help="where the two tables go (reproduce.sh: repro/paper_35b/<stamp>, never paper/)")
    args = ap.parse_args()
    M = Path(args.metrics_dir)
    if not M.is_absolute():
        M = ROOT / M
    met, summ = pd.read_csv(M / "metrics.csv"), pd.read_csv(M / "summary.csv")
    info = json.loads((M / "info.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(M / "paired.csv")
    chance = info["chance_by_Emain_distribution"]["E-main"]
    head = (f"> **annotation=split_with_cross_review · TẠM THỜI** (hai người gán chia đôi rồi rà chéo: A dòng 1–150, B dòng 151–300; "
            f"không có hai nhãn độc lập nên không có kappa; tạm thời tới khi gói mù được người ngoài A, B gán; "
            f"file đã khóa vẫn mang cờ cũ `single_annotator=true`; Sửa đổi 3, `4b8845a`). Nguồn: "
            f"`outputs/3.5b/metrics/metrics.csv`, `summary.csv`, `paired.csv`, `info.json`; tính từ dự đoán đã khóa "
            f"`outputs/3.5b/preds/` (manifest sha256 `{info['preds_manifest_sha256'][:16]}…`) tại commit "
            f"`{info['git_commit'][:7]}`. Đăng ký trước: `docs/eval_preregistration.md`, Sửa đổi 2 (`3d61db8`), Sửa đổi 3 (`4b8845a`). "
            f"E-annA = E-careful, E-annB = E-fast trong file đã khóa.")
    lines = ["# Bảng: đánh giá trên nhãn người (E-main, n = 217, 9 trận)", "", head, "",
             "Chỉ số chính: macro-F1 4 lớp; dự đoán `ambiguous` tính là sai. Không gộp seed.", "",
             "## Model đã đăng ký (M1–M6)", "", model_rows(met, summ, ORDER), "", NOTE9, "",
             "## Baseline tham khảo (không huấn luyện, ngoài danh sách đăng ký)", "", model_rows(met, summ, REF), "",
             f"- `B_suggested_tactic`: nhãn gợi ý Stage 2 mà người gán **đã thấy**. **Bị thổi phồng do lộ gợi ý**; "
             f"không dùng làm mốc so sánh.",
             f"- `B_majority_Emain`: luôn đoán lớp đông nhất của E-main ({info['majority_Emain_class']}); dùng phân bố nhãn người.",
             f"- Chance theo phân bố lớp E-main: macro-F1 trung bình {chance['mean']:.3f} "
             f"(2,5–97,5%: {chance['p2.5']:.3f}–{chance['p97.5']:.3f}; 2000 lần rút).", "", NOTE9, "",
             "## Phân tích khám phá, không đăng ký trước", "", model_rows(met, summ, EXPL), "", NOTE9, "",
             "## So sánh cặp (bootstrap theo trận, ghép cặp; A − B trên macro-F1 trung bình 3 seed)", "",
             "Bản đăng ký không liệt kê phép so cặp. Các cặp dưới đây lấy theo prompt 3.5b B3/B4; hai cặp cuối là khám phá.", "",
             "| loại | A | B | tập | A − B | CI 95% | P(Δ ≤ 0) |", "|---|---|---|---|---|---|---|"]
    for _, r in pairs.iterrows():
        lines.append(f"| {r['kind']} | {r['A']} | {r['B']} | {SHOW.get(r['subset'], r['subset'])} | {r['diff']:+.3f} | "
                     f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {r['p_le_0']:.3f} |")
    lines += ["", NOTE9, ""]
    # sensitivity
    sub = ["E-main", "E-careful", "E-fast", "E-unseen", "E-main_val_games", "all229_5class"]
    piv = summ.pivot(index="model", columns="subset", values="macro_f1_mean").reindex(ORDER + EXPL + REF)[sub]
    lines += ["## Độ nhạy theo tập (macro-F1 trung bình seed)", "",
              "| Model | " + " | ".join(f"{SHOW.get(s, s)} (n={info['subset_n'][s]}, {info['subset_n_games'][s]} trận)" for s in sub) + " |",
              "|---|" + "---|" * len(sub)]
    for m, r in piv.iterrows():
        lines.append(f"| {m} | " + " | ".join(f(r[s]) for s in sub) + " |")
    lines += ["", "E-all-matched trùng E-main (Sửa đổi 2). `all229_5class` là chỉ số phụ 5 lớp (unclear ↔ ambiguous). "
              "E-unseen chỉ báo, không diễn giải theo lớp. `E-main_val_games` chỉ có 2 trận.", ""]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "table_human_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit = json.loads((ROOT / "reports/3.5b-0/audit.json").read_text(encoding="utf-8"))
    la = ["# Bảng: kiểm định nhãn tay (bảng Stage 2, hai người gán chia đôi + rà chéo)", "",
          "> annotation=split_with_cross_review (Sửa đổi 3; file đã khóa ghi `single_annotator=true`). Nguồn: `reports/3.5b-0_report.md`, `reports/3.5b-0/audit.json`, "
          "`reports/3.5b-0/tables.md` (commit `a8851b5`), `reports/3.5b-B0/a6_coverage.md` (commit `7096932`).", "",
          "| Mục | Giá trị |", "|---|---|",
          "| Dòng / possession / trận | 300 / 300 / 10 |",
          "| Nhãn: motion / fast_break / isolation / pick_and_roll / unclear | 96 / 63 / 54 / 54 / 33 |",
          "| Mẫu chọn | phân tầng theo `suggested_tactic` (75 mỗi lớp); không phản ánh phân phối thật |",
          "| Khớp pipeline JSON (IoU ≥ 0,5) | 229 / 300 (trận 0021500503 ngoài pipeline: 33 dòng) |",
          "| E-main (khớp, không unclear) | 217: PnR 39, iso 40, motion 85, FB 53; 9 trận; 0 ở trận test |",
          "| Đồng ý với gợi ý, dòng 1–150 (A) / 151–300 (B) | 84/118 = 0,712 / 122/149 = 0,819 |",
          "| OR nửa B so với nửa A (điều chỉnh lớp gợi ý + review); khác biệt giữa hai người gán, không tách được khỏi vị trí dòng | 2,03 (CI Wald 1,10–3,73), p LR 0,022 |",
          "| unclear dòng 1–150 (A) / 151–300 (B) | 32 / 1 |",
          "| Dòng có ghi chú 1–150 (A) / 151–300 (B) | 109 / 0 |",
          "| Ghi chú có ≥ 1 thẻ (v1 / v2) | 63 / 70 trên 109 |",
          "| `possession_cut_error` (v1 / v2, cận dưới) | 14 / 18 |",
          "| `early_offense` | 27 |",
          "| Kappa giữa người | không tính được (không có hai nhãn độc lập trên cùng possession); gói mù 60 pha chờ một người ngoài A, B gán |", ""]
    (out_dir / "table_label_audit.md").write_text("\n".join(la) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
