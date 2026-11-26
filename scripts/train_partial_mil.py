#!/usr/bin/env python3
"""Run Stage-2 partial Swin-T + Gated Attention MIL fine-tuning ablation (last_block / last_stage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from echinomil.training.partial_finetune import PartialFinetuneConfig, train_partial_mil_cv
from echinomil.utils import load_yaml


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run audited Stage-2 partial Swin-T fine-tuning ablation (last_block or last_stage)."
    )
    parser.add_argument(
        "--stage1-dir",
        type=Path,
        required=True,
        help="Stage-1 output directory containing fold_*/best_model.pth and manifest_fold.csv.",
    )
    parser.add_argument(
        "--stage2-dir",
        type=Path,
        required=True,
        help="Stage-2 output directory containing fold_*/fold_*_best_aggregator.pth.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for partial fine-tuning artifacts.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config (e.g., configs/ablation_aggregators.yaml).",
    )
    parser.add_argument(
        "--variant",
        choices=("last_block", "last_stage"),
        default="last_block",
        help="Swin-T unfreezing scope (default: last_block).",
    )
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--max-frames-per-forward", type=int, default=None, help="Chunk size for encoder forward.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = load_yaml(args.config) if args.config is not None else {}
    cfg = PartialFinetuneConfig.from_dict(payload, variant_override=args.variant)

    if args.epochs is not None:
        cfg.epochs = int(args.epochs)
    if args.patience is not None:
        cfg.patience = int(args.patience)
    if args.max_frames_per_forward is not None:
        cfg.max_frames_per_forward = int(args.max_frames_per_forward)
    if args.grad_accum_steps is not None:
        cfg.grad_accum_steps = int(args.grad_accum_steps)
    if args.device is not None:
        cfg.device = str(args.device)
    if args.seed is not None:
        cfg.seed = int(args.seed)
    if args.no_amp:
        cfg.amp = False

    folds = (
        None
        if args.folds.strip().lower() == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )

    summary = train_partial_mil_cv(
        stage1_dir=args.stage1_dir,
        stage2_dir=args.stage2_dir,
        output_dir=args.output_dir,
        config=cfg,
        folds=folds,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
