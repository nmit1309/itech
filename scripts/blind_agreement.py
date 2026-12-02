"""
Phase 3.5b-0, part A5: agreement between the original Stage 2 annotator and the blind second annotator.

Cohen's kappa overall and per half (rows 1-150 / 151-300 of the original table), confusion matrix
(rows = original final_label, columns = blind label) and 95% percentile bootstrap CIs, by possession and
by game (cluster), 2000 resamples with a fixed seed.

  python scripts/blind_agreement.py --filled <returned sheet.csv>     # real run, once the sheet is back
  python scripts/blind_agreement.py --demo                            # fake labels, proves the code runs

--demo never reads a filled sheet; it draws labels that agree with the key with probability 0.7.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.labeling.stage2 import HALF_SPLIT, STAGE2_LABELS, bootstrap_kappa, clean_label, cohen_kappa

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 2000, 20261202


def read_filled(path: Path, key: pd.DataFrame) -> pd.Series:
    sheet = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    labels = sheet.set_index("id")["label"].map(clean_label)
    problems = []
    if set(labels.index) != set(key["blind_id"]):
        problems.append(f"ids differ from the key: missing {sorted(set(key.blind_id) - set(labels.index))}, "
                        f"unknown {sorted(set(labels.index) - set(key.blind_id))}")
    bad = labels[~labels.isin(STAGE2_LABELS)]
    if len(bad):
        problems.append(f"labels outside {STAGE2_LABELS}: {bad.to_dict()}")
    if problems:
        raise SystemExit("refused: " + "; ".join(problems))
    return labels


def summarize(a: np.ndarray, b: np.ndarray, games: np.ndarray, seed: int) -> dict:
    return {
        "n": int(len(a)), "agreement": float(np.mean(a == b)), "kappa": cohen_kappa(a, b),
        "ci_possession": bootstrap_kappa(a, b, None, N_BOOT, seed),
        "ci_game": bootstrap_kappa(a, b, games, N_BOOT, seed + 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", default=str(ROOT / "data/annotations/blind_key/blind_key_v1.csv"))
    ap.add_argument("--filled", help="sheet.csv returned by the second annotator")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", help="directory for agreement.json and confusion.csv (refuses an existing one)")
    args = ap.parse_args()
    if bool(args.filled) == bool(args.demo):
        raise SystemExit("give exactly one of --filled or --demo")

    key = pd.read_csv(args.key, dtype=str, keep_default_na=False, encoding="utf-8")
    if args.demo:
        rng = np.random.default_rng(0)
        other = [rng.choice([l for l in STAGE2_LABELS if l != t]) for t in key["final_label"]]
        blind = pd.Series(np.where(rng.random(len(key)) < 0.7, key["final_label"], other), index=key["blind_id"])
    else:
        blind = read_filled(Path(args.filled), key)

    a = key["final_label"].to_numpy(object)
    b = blind.loc[key["blind_id"]].to_numpy(object)
    games = key["game_id"].to_numpy()
    first = key["row_order"].astype(int).to_numpy() <= HALF_SPLIT
    result = {
        "source": "DEMO (fake labels, not a result)" if args.demo else "blind second annotator",
        "overall": summarize(a, b, games, SEED),
        "rows_1_150": summarize(a[first], b[first], games[first], SEED + 10),
        "rows_151_300": summarize(a[~first], b[~first], games[~first], SEED + 20),
        "n_boot": N_BOOT, "seed": SEED,
    }
    cm = pd.crosstab(pd.Series(a, name="original"), pd.Series(b, name="blind")).reindex(
        index=STAGE2_LABELS, columns=STAGE2_LABELS, fill_value=0)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(cm.to_string())
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=False)
        (out / "agreement.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        cm.to_csv(out / "confusion.csv", encoding="utf-8")


if __name__ == "__main__":
    main()
