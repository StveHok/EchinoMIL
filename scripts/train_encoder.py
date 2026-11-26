#!/usr/bin/env python3
"""Train 5-fold Stage-1 image encoder (Swin-T or EfficientNet-B2) and export features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from echinomil.data.datasets import load_image_manifest
from echinomil.data.splits import load_fold_assignments
from echinomil.training.stage1_encoder import Stage1Config, train_stage1_cv
from echinomil.utils import load_yaml


def _str_to_bool(value: str) -> bool:
    low = str(value).strip().lower()
    if low in {"1", "true", "yes", "y"}:
        return True
    if low in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean string, got {value!r}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 5-fold Stage-1 image encoder and export 769-d / 1409-d features."
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML config (e.g., configs/echinomil_swin_t.yaml).")
    parser.add_argument("--manifest-csv", type=Path, required=True, help="De-identified static ROI manifest CSV.")
    parser.add_argument("--splits-csv", type=Path, required=True, help="Patient-grouped 5-fold splits CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for fold checkpoints and features.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional base dir for relative image paths.")
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--freeze-epochs", type=int, default=None, help="Override frozen warm-up epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override mini-batch size.")
    parser.add_argument("--pretrained", type=_str_to_bool, default=None, help="Override pretrained ImageNet weights (true/false).")
    parser.add_argument("--device", type=str, default=None, help="Override compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seed", type=int, default=None, help="Override base random seed.")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader worker count.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = Stage1Config.from_dict(load_yaml(args.config))

    if args.epochs is not None:
        cfg.epochs = int(args.epochs)
    if args.freeze_epochs is not None:
        cfg.freeze_epochs = int(args.freeze_epochs)
    if args.patience is not None:
        cfg.patience = int(args.patience)
    if args.batch_size is not None:
        cfg.batch_size = int(args.batch_size)
    if args.pretrained is not None:
        cfg.pretrained = bool(args.pretrained)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.num_workers is not None:
        cfg.num_workers = int(args.num_workers)
    if args.no_amp:
        cfg.amp = False

    manifest_rows = load_image_manifest(
        args.manifest_csv,
        base_dir=args.base_dir,
        require_labels=True,
        verify_exists=True,
    )
    split_assignments = load_fold_assignments(args.splits_csv)
    folds = (
        None
        if args.folds.strip().lower() == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )

    summary = train_stage1_cv(
        manifest_rows=manifest_rows,
        split_assignments=split_assignments,
        output_dir=args.output_dir,
        config=cfg,
        folds=folds,
        base_dir=args.base_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
