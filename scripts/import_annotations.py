"""
Read the three annotators' files, check them, measure agreement and write the hand set.

Refuses any file with a wrong id, a missing row or a label outside the 4 classes + other.
Writes manual_labels.csv (label_source=manual), disagreements.csv and agreement.json.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from smartcoach.config import load_config
from smartcoach.labeling.annotation import agreement_report, build_manual_set, read_annotator_file

ROOT = Path(__file__).resolve().parents[1]


def import_annotations(files: dict, key_path: str | Path, out_dir: str | Path) -> dict:
    """files maps annotator name to path. Nothing is written unless every file is valid."""
    key = pd.read_csv(key_path, dtype=str, keep_default_na=False, encoding="utf-8")
    labels = {name: read_annotator_file(path, name, key) for name, path in files.items()}
    shared = key.loc[key["assigned_to"].str.split(",").str.len() == len(files), "id"].tolist()
    report = agreement_report(labels, shared)
    manual, disagreements = build_manual_set(labels, key)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manual.to_csv(out / "manual_labels.csv", index=False, encoding="utf-8")
    disagreements.to_csv(out / "disagreements.csv", index=False, encoding="utf-8")
    report |= {"n_manual": len(manual), "n_disagreements": len(disagreements)}
    (out / "agreement.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    cfg = load_config(ROOT / "configs" / "labeling.yaml")["annotation"]
    base = ROOT / cfg["out_dir"]
    parser = argparse.ArgumentParser(description=__doc__)
    for name in cfg["annotators"]:
        parser.add_argument(f"--{name}", default=str(base / f"sheet_{name}.csv"), help=f"filled file of annotator {name}")
    parser.add_argument("--key", default=str(base / "key.csv"))
    parser.add_argument("--out", default=str(base))
    args = parser.parse_args()
    files = {name: getattr(args, name) for name in cfg["annotators"]}
    print(json.dumps(import_annotations(files, args.key, args.out), indent=2))


if __name__ == "__main__":
    main()
