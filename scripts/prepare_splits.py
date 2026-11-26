#!/usr/bin/env python3
"""Generate leakage-free patient-grouped 5-fold outer CV and inner validation splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from echinomil.data.datasets import load_image_manifest
from echinomil.data.splits import generate_cv_splits, summarize_splits, write_splits_csv
from echinomil.utils import load_yaml, save_json


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate patient-grouped stratified 5-fold CV splits with shared-accession isolation."
    )
    parser.add_argument("--manifest-csv", type=Path, required=True, help="De-identified static image manifest CSV.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Destination path for cv_splits.csv.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON summary output path.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config for num_folds/seed/inner_val_ratio.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional base directory for relative paths.")
    parser.add_argument("--num-folds", type=int, default=None, help="Number of outer CV folds (default: 5).")
    parser.add_argument("--inner-val-ratio", type=float, default=None, help="Inner validation ratio (default: 0.15).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: 44).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_yaml(args.config) if args.config is not None else {}
    num_folds = int(args.num_folds if args.num_folds is not None else cfg.get("num_folds", 5))
    inner_val_ratio = float(
        args.inner_val_ratio if args.inner_val_ratio is not None else cfg.get("inner_val_ratio", 0.15)
    )
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 44))

    rows = load_image_manifest(
        args.manifest_csv,
        base_dir=args.base_dir,
        require_labels=True,
        verify_exists=False,
    )
    split_rows = generate_cv_splits(
        rows,
        num_folds=num_folds,
        inner_val_ratio=inner_val_ratio,
        seed=seed,
        label_col="label_name" if rows and "label_name" in rows[0] else "label",
    )
    write_splits_csv(args.output_csv, split_rows)
    summary = {
        "num_folds": num_folds,
        "inner_val_ratio": inner_val_ratio,
        "seed": seed,
        "n_rows": len(split_rows),
        "n_patients": len({r["patient_id"] for r in split_rows}),
        **summarize_splits(split_rows),
    }
    summary_path = args.summary_json or args.output_csv.with_suffix(".summary.json")
    save_json(summary_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
