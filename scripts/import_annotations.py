"""
Read the three annotators' files, check them, measure agreement and write the hand set.

Refuses any file with a wrong id, a missing row or a label outside the 4 classes + other.
Writes manual_labels.csv (label_source=manual), disagreements.csv and agreement.json.

--stage2 RAW (3.5b-0): import the hand-labeled Stage 2 table (one annotator) instead. The raw file is only
read; final_label is stripped of all whitespace and must be one of the 4 classes or unclear, otherwise
nothing is written. Writes data/annotations/stage2_labels_v1.parquet and stage2_import_audit.json.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from smartcoach.config import load_config
from smartcoach.labeling.annotation import agreement_report, build_manual_set, read_annotator_file
from smartcoach.labeling.stage2 import read_stage2_labels, sha256_file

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


def import_stage2(raw_path: str | Path, out_dir: str | Path, version: str = "v1") -> dict:
    """Clean the Stage 2 table into stage2_labels_<version>.parquet; refuses to overwrite."""
    out = Path(out_dir)
    target = out / f"stage2_labels_{version}.parquet"
    if target.exists():
        raise FileExistsError(f"{target.name} exists; bump --version instead of overwriting")
    labels, audit = read_stage2_labels(raw_path)
    out.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(target, index=False)
    audit |= {"raw_file": Path(raw_path).name, "raw_sha256": sha256_file(raw_path),
              "output_file": target.name, "output_sha256": sha256_file(target)}
    (out / f"stage2_import_audit_{version}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    return audit


def main() -> None:
    cfg = load_config(ROOT / "configs" / "labeling.yaml")["annotation"]
    base = ROOT / cfg["out_dir"]
    parser = argparse.ArgumentParser(description=__doc__)
    for name in cfg["annotators"]:
        parser.add_argument(f"--{name}", default=str(base / f"sheet_{name}.csv"), help=f"filled file of annotator {name}")
    parser.add_argument("--key", default=str(base / "key.csv"))
    parser.add_argument("--out", default=str(base))
    parser.add_argument("--stage2", help="hand-labeled Stage 2 table (raw, read only); switches to 3.5b-0 import")
    parser.add_argument("--stage2-out", default=str(ROOT / "data" / "annotations"))
    parser.add_argument("--version", default="v1")
    args = parser.parse_args()
    if args.stage2:
        print(json.dumps(import_stage2(args.stage2, args.stage2_out, args.version), ensure_ascii=False, indent=2))
        return
    files = {name: getattr(args, name) for name in cfg["annotators"]}
    print(json.dumps(import_annotations(files, args.key, args.out), indent=2))


if __name__ == "__main__":
    main()
