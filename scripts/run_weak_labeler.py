"""Label the usable real possessions with the geometric rules and print the Phase 3.4c statistics."""

import argparse
import copy
import hashlib
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from smartcoach.config import load_config
from smartcoach.data.dataset import apply_labels, check_game_split, split_by_game
from smartcoach.features.handcrafted import possession_matrix
from smartcoach.labeling.report import eta_squared
from smartcoach.labeling.weak import AMBIGUOUS, label_table
from smartcoach.schema import TACTIC_CLASSES

ROOT = Path(__file__).resolve().parents[1]
STRONG_RHO = 0.5
EXTREME_HIGH = 0.6
EXTREME_LOW = 0.03
ISOLATION_OPTION_FAR_FT = 10.0  # measured for the team to compare, never applied here


def distribution(labels: pd.Series) -> pd.DataFrame:
    counts = labels.value_counts().reindex([*TACTIC_CLASSES, AMBIGUOUS], fill_value=0)
    return pd.DataFrame({"n": counts, "share": (counts / len(labels)).round(4)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "labeling.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    possession_cfg = load_config(ROOT / "configs" / "possession.yaml")
    data_cfg = load_config(ROOT / "configs" / "data.yaml")
    features_cfg = load_config(ROOT / "configs" / "features.yaml")

    with (ROOT / possession_cfg["output"]["possessions"]).open("rb") as f:
        possessions = pickle.load(f)
    print(f"possessions: {len(possessions)}; games: {len({p.game_id for p in possessions})}")

    table = label_table(possessions, cfg)
    out = ROOT / cfg["output"]["labels"]
    table.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    again = label_table(possessions, cfg).to_csv(index=False, lineterminator="\n").replace("\r\n", "\n")
    same = hashlib.sha256(again.encode("utf-8")).hexdigest() == digest
    print(f"saved {out.relative_to(ROOT)}; sha256 {digest}; second run identical: {same}")

    print("\n=== Label distribution ===")
    shares = distribution(table["label"])
    print(shares.to_string())
    print(f"ambiguous: {(table['label'] == AMBIGUOUS).mean():.2%}; of which no rule fired: "
          f"{(table['reasons'] == 'no rule fired').mean():.2%} of all, margin or tie: "
          f"{((table['label'] == AMBIGUOUS) & (table['reasons'] != 'no rule fired')).mean():.2%} of all")
    fired = table[[f"score_{name}" for name in TACTIC_CLASSES]].gt(0)
    print("rules fired per possession:", fired.sum(axis=1).value_counts().sort_index().to_dict())
    print("fired per rule:", fired.sum().to_dict())
    per_game = pd.crosstab(table["game_id"], table["label"], normalize="index")
    print("share per game (min/median/max):")
    print(per_game.agg(["min", "median", "max"]).T.round(3).to_string())
    extreme = shares[(shares.index != AMBIGUOUS) & ((shares["share"] > EXTREME_HIGH) | (shares["share"] < EXTREME_LOW))]
    print(f"classes outside {EXTREME_LOW:.0%}-{EXTREME_HIGH:.0%} of all possessions: {extreme['share'].to_dict() or 'none'}")

    print("\n=== Margin ===")
    print("all:", table["margin"].describe(percentiles=[.05, .25, .5, .75, .95]).round(3).to_dict())
    edges = [0, 1e-9, cfg["scoring"]["min_margin"], 0.25, 0.5, 0.75, 1.0001]
    print("histogram:", pd.cut(table["margin"], edges, right=False).value_counts().sort_index().to_dict())

    print("\n=== Association with T (eta squared) ===")
    clear = table[table["label"] != AMBIGUOUS]
    print(f"T vs label, 5 groups including ambiguous: {eta_squared(table['T'], table['label']):.4f}")
    print(f"T vs label, 4 clear classes: {eta_squared(clear['T'], clear['label']):.4f}")
    print("median T:", table.groupby("label")["T"].median().to_dict())

    print("\n=== Association with features.yaml (eta squared; 4 clear classes | 5 groups) ===")
    names = features_cfg["possession_features"]
    features = pd.DataFrame(possession_matrix(possessions, features_cfg), columns=names)
    rows = [{"feature": name, "eta2_clear": eta_squared(features.loc[clear.index, name], clear["label"]),
             "eta2_all": eta_squared(features[name], table["label"]),
             "rho_T": features[name].corr(table["T"], method="spearman")} for name in names]
    print(pd.DataFrame(rows).sort_values("eta2_clear", ascending=False).round(4).to_string(index=False))

    print("\n=== Circularity: rule inputs vs features (Spearman on all possessions) ===")
    circular = []
    for rule_input, declared in cfg["circularity"].items():
        rhos = features.corrwith(table[rule_input], method="spearman").dropna()
        top = rhos.abs().idxmax()
        strong = sorted(rhos.index[rhos.abs() >= STRONG_RHO])
        circular.append({"rule_input": rule_input, "declared": ",".join(declared) or "-", "nearest": top,
                         "rho": round(rhos[top], 3), "strong": ",".join(strong) or "-",
                         "rho_T": round(table[rule_input].corr(table["T"], method="spearman"), 3)})
    print(pd.DataFrame(circular).to_string(index=False))
    union = sorted({f for row in circular for f in row["strong"].split(",") if f != "-"}
                   | {f for declared in cfg["circularity"].values() for f in declared})
    print(f"features to remove in the 3.5 ablation ({len(union)}): {union}")

    print("\n=== Definition options measured (no threshold is chosen from these) ===")
    pop_cfg = copy.deepcopy(cfg)
    pop_cfg["pick_and_roll"]["allow_pop"] = True
    pop = label_table(possessions, pop_cfg)["label"]
    print("pick_and_roll A (roll only, in use) vs B (roll or pop):")
    print(pd.DataFrame({"A": distribution(table["label"])["share"], "B": distribution(pop)["share"]}).to_string())
    print(f"labels changed by B: {(pop != table['label']).mean():.2%}")
    passes_per_10s = table["motion_offense.n_passes"] / (table["T"] / cfg["fps"]) * 10
    print(f"motion passes as a count: rho with T {table['motion_offense.n_passes'].corr(table['T'], method='spearman'):.3f}; "
          f"as a rate per 10 s: rho with T {passes_per_10s.corr(table['T'], method='spearman'):.3f}")

    iso = cfg["isolation"]
    conditions = {
        "hold_share": table["isolation.hold_share"] >= iso["min_hold_share"],
        "far_share": table["isolation.far_share"] >= iso["min_far_share"],
        "off_ball_speed": table["isolation.off_ball_speed"] < cfg["moving_speed_ft_s"],
        "no_screen": table["pick_and_roll.n_screens"] == 0,
    }
    print("isolation, possessions passing each condition:", {k: int(v.sum()) for k, v in conditions.items()},
          "all:", int(np.logical_and.reduce(list(conditions.values())).sum()))
    wider_cfg = copy.deepcopy(cfg)
    wider_cfg["isolation"]["far_min_ft"] = ISOLATION_OPTION_FAR_FT
    wider = label_table(possessions, wider_cfg)["label"]
    print(f"isolation A (far_min {iso['far_min_ft']} ft, in use) vs B (far_min {ISOLATION_OPTION_FAR_FT} ft):")
    print(pd.DataFrame({"A": distribution(table["label"])["share"], "B": distribution(wider)["share"]}).to_string())

    print("\n=== Split by game ===")
    labeled = apply_labels(possessions, table)
    ratios = (data_cfg["train_ratio"], data_cfg["val_ratio"], data_cfg["test_ratio"])
    parts = split_by_game(labeled, ratios, seed=data_cfg["seed"])
    counts = check_game_split(*parts)
    for name, part in zip(("train", "val", "test"), parts):
        ambiguous = sum(p.label is None for p in part)
        print(f"{name}: {len({p.game_id for p in part})} games, {len(part)} possessions, "
              f"{counts[name]}, ambiguous {ambiguous}")


if __name__ == "__main__":
    main()
