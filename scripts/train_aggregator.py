#!/usr/bin/env python3
"""Train 5-fold Stage-2 patient-level MIL aggregator with inner-val temperature scaling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from echinomil.training.stage2_aggregator import Stage2Config, train_stage2_cv
from echinomil.utils import load_yaml


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 5-fold Stage-2 MIL aggregator and fit inner-validation scalar temperatures."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML config (e.g., configs/echinomil_swin_t.yaml or configs/ablation_aggregators.yaml).",
    )
    parser.add_argument(
        "--feature-dir",
        type=Path,
        required=True,
        help="Directory containing Stage-1 fold_*/features.npz archives.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for fold checkpoints, temperatures.json, and OOF predictions.",
    )
    parser.add_argument(
        "--aggregator",
        type=str,
        default=None,
        help="Optional aggregator override (gated_attention, feature_mean, probability_mean, set_transformer, mamba_style).",
    )
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--no-temperature-scaling", action="store_true", help="Disable inner-val temperature fitting.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = Stage2Config.from_dict(load_yaml(args.config), aggregator_override=args.aggregator)

    if args.epochs is not None:
        cfg.epochs = int(args.epochs)
    if args.patience is not None:
        cfg.patience = int(args.patience)
    if args.lr is not None:
        cfg.lr = float(args.lr)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.no_temperature_scaling:
        cfg.fit_temperature = False

    folds = (
        None
        if args.folds.strip().lower() == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )

    summary = train_stage2_cv(
        feature_dir=args.feature_dir,
        output_dir=args.output_dir,
        config=cfg,
        folds=folds,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
