"""
KHÁM PHÁ, bổ sung sau (09/12/2026): độ nhạy theo seed của CI bootstrap ghép cặp M4 - M3 trên E-annA-v1
(dòng sổ review_v2_report-1309, cận dưới in "0,003"). Không thay số nào đã đăng ký.

Dùng đúng hàm chính thức `manual_eval.paired_bootstrap_macro_f1` và đúng dữ liệu của `scripts/labels_v2.py score`
(23 file dự đoán đã khóa, nhãn v1, E-annA = possession khớp pipeline có nhãn thuộc 4 lớp và row_order <= 150).
Chỉ đổi seed và số lần lặp:
  - kiểm trước: seed và n của config (configs/eval_manual_35b.yaml) phải cho lại đúng ci_lo trong
    reports/review_v2/metrics/paired.csv;
  - rồi 40 seed (1..40), mỗi seed với n = 2000 (như config) và n = 20000.

  python scripts/review_v2_seed_sensitivity.py --out outputs/3.5b_v2/seed_<run>

Khoảng 1 phút, cây sạch. Ghi seeds.csv và summary.json vào --out (gitignore); bản commit chép sang
reports/review_v2_seed_sensitivity/ và được báo ở reports/review_v2_bootstrap_seed_sensitivity.md.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from smartcoach.config import load_config  # noqa: E402
from smartcoach.evaluation import manual_eval as me  # noqa: E402
from smartcoach.training import weak_baselines as wb  # noqa: E402

FLAG = "KHÁM PHÁ, bổ sung sau: độ nhạy theo seed của bootstrap; không thay số đã đăng ký"
SEEDS = list(range(1, 41))
N_BOOTS = (2000, 20000)
SUBSET = "E-annA-v1"
OFFICIAL = ROOT / "reports/review_v2/metrics/paired.csv"


def _labels_v2():
    spec = importlib.util.spec_from_file_location("labels_v2", ROOT / "scripts" / "labels_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def inputs():
    """Same arrays as labels_v2.cmd_score for version v1, subset E-annA."""
    lv2 = _labels_v2()
    cfg = load_config(ROOT / "configs/eval_manual_35b.yaml")
    _, frames = lv2.ev.load_frozen(cfg)
    if len(frames) != 23:
        raise SystemExit(f"expected 23 locked files, got {len(frames)}")
    if lv2.sha256_file(lv2.V1) != cfg["labels_sha256"]:
        raise SystemExit("v1 labels sha256 differs from the config")
    base = next(iter(frames.values()))[["pipe_id", "stage1_id", "game_id"]]
    games = base["game_id"].to_numpy()
    pid = base["pipe_id"].to_numpy()
    preds = {k: df.set_index("pipe_id").reindex(pid)["pred"].to_numpy(dtype=object) for k, df in frames.items()}
    lab = pd.read_parquet(lv2.V1)[["possession_id", "final_label", "row_order"]]
    merged = base.merge(lab, left_on="stage1_id", right_on="possession_id", how="left")
    m = lv2.subsets(merged, merged["final_label"])["E-annA"]
    true = merged["final_label"].to_numpy(dtype=object)[m]
    a = [preds[k][m] for k in sorted(k for k in preds if k[0] == "M4_xgboost_all21")]
    b = [preds[("M3_weak_rule", None)][m]]
    return cfg["bootstrap"], true, a, b, games[m]


def run(out: Path) -> int:
    snap = wb.prepare_output_dir(out)
    boot, true, a, b, games = inputs()
    off = pd.read_csv(OFFICIAL)
    off = off[off["subset"] == SUBSET].iloc[0]
    res = me.paired_bootstrap_macro_f1(true, a, b, games, boot["n"], boot["seed"], boot["level"])
    if abs(res["ci_lo"] - off["ci_lo"]) > 1e-12 or abs(res["ci_hi"] - off["ci_hi"]) > 1e-12:
        raise SystemExit(f"official CI not reproduced: {res['ci_lo']}, {res['ci_hi']} vs {off['ci_lo']}, {off['ci_hi']}")
    rows = []
    for n_boot in N_BOOTS:
        for s in SEEDS:
            r = me.paired_bootstrap_macro_f1(true, a, b, games, n_boot, s, boot["level"])
            rows.append({"n_boot": n_boot, "seed": s, "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p_le_0": r["p_le_0"]})
    df = pd.DataFrame(rows)
    per_n = []
    for n_boot, g in df.groupby("n_boot", sort=True):
        per_n.append({"n_boot": int(n_boot), "n_seeds": int(len(g)), "ci_lo_min": float(g.ci_lo.min()),
                      "ci_lo_median": float(g.ci_lo.median()), "ci_lo_max": float(g.ci_lo.max()),
                      "n_ci_lo_below_0": int((g.ci_lo < 0).sum()),
                      "pct_ci_lo_below_0": float(100.0 * (g.ci_lo < 0).mean()),
                      "ci_hi_median": float(g.ci_hi.median()), "p_le_0_median": float(g.p_le_0.median())})
    summary = {"flag": FLAG, "git": snap, "subset": SUBSET, "comparison": "M4 - M3",
               "official": {"n_boot": int(boot["n"]), "seed": int(boot["seed"]), "level": float(boot["level"]),
                            "diff": float(res["diff"]), "ci_lo": float(res["ci_lo"]), "ci_hi": float(res["ci_hi"]),
                            "n": int(res["n"]), "n_units": int(res["n_units"]), "reproduced": True},
               "seeds": {"first": SEEDS[0], "last": SEEDS[-1], "count": len(SEEDS)},
               "per_n_boot": per_n}
    df.to_csv(out / "seeds.csv", index=False, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[{FLAG}]")
    print(f"official seed {boot['seed']} n={boot['n']}: ci_lo {res['ci_lo']:.6f} (reproduced)")
    print(pd.DataFrame(per_n).to_string(index=False))
    print(f"-> {out}")
    return 0


def main(argv=None) -> int:
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # Windows console: Vietnamese flag line
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    return run(Path(ap.parse_args(argv).out))


if __name__ == "__main__":
    raise SystemExit(main())
