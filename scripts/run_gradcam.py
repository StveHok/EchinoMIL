#!/usr/bin/env python3
"""Generate end-to-end patient-level Swin-T Grad-CAM overlays, active-sector metrics, and attention contact sheets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image
import torch

from echinomil.data.roi import crop_ultrasound_roi, get_eval_transform
from echinomil.data.video import sample_video_frames
from echinomil.inference.predictor import SUPPORTED_IMAGE_SUFFIXES
from echinomil.interpretability.attention import (
    compute_attention_concentration,
    save_attention_contact_sheet,
)
from echinomil.interpretability.gradcam import (
    compute_active_sector_concentration,
    compute_bag_e2e_gradcam_with_metadata,
    save_gradcam_overlay,
)
from echinomil.models.checkpoint import load_fold_models
from echinomil.utils import configure_strict_fp32, ensure_dir, get_device, save_json


def _load_images_for_gradcam(
    *,
    static_dir: Path | None,
    images: Sequence[Path] | None,
    videos: Sequence[Path] | None,
    budget: int,
    apply_roi: bool,
    input_size: int,
) -> tuple[List[Image.Image], List[str]]:
    pil_images: List[Image.Image] = []
    frame_ids: List[str] = []

    if videos:
        sampled = sample_video_frames(videos, budget=int(budget), input_size=int(input_size))
        if not sampled["frames"]:
            raise RuntimeError(f"No usable video frames sampled (status={sampled.get('status')}).")
        for idx, item in enumerate(sampled["frames"]):
            pil_images.append(item["image"].convert("RGB"))
            frame_ids.append(f"rank{idx:02d}_frame{int(item['global_frame_index']):05d}")
        return pil_images, frame_ids

    if static_dir is not None:
        paths = sorted(
            p for p in static_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        )
    elif images:
        paths = [Path(p) for p in images]
    else:
        raise ValueError("Provide --static-dir, --images, or --videos.")

    if not paths:
        raise FileNotFoundError("No input images found for Grad-CAM.")

    for path in paths:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            if apply_roi:
                rgb = crop_ultrasound_roi(rgb, input_size=int(input_size))
            else:
                rgb = rgb.resize((int(input_size), int(input_size)), Image.Resampling.BILINEAR)
            pil_images.append(rgb)
            frame_ids.append(path.name)
    return pil_images, frame_ids


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute end-to-end patient-level Swin-T Grad-CAM heatmaps, active-sector ratio, and attention contact sheet."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--static-dir", type=Path, help="Directory of static ultrasound images for one patient.")
    source.add_argument("--images", type=Path, nargs="+", help="Explicit list of static image paths.")
    source.add_argument("--videos", type=Path, nargs="+", help="One or more sweep video paths.")

    parser.add_argument("--checkpoint-dir", type=Path, default=None, help="Unified dir with encoders/ and aggregators/.")
    parser.add_argument("--encoder-dir", type=Path, default=None, help="Stage-1 encoder checkpoints directory.")
    parser.add_argument("--aggregator-dir", type=Path, default=None, help="Stage-2 aggregator checkpoints directory.")
    parser.add_argument("--temperatures-json", type=Path, default=None, help="Fold temperatures JSON.")
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'.")
    parser.add_argument("--patient-id", type=str, default="PATIENT", help="De-identified patient identifier.")
    parser.add_argument(
        "--target-class",
        type=str,
        default="auto",
        help="Target class for Grad-CAM margin ('auto', 'AE', 'CE', '0', or '1').",
    )
    parser.add_argument("--budget", type=int, default=8, help="Video frame budget when using --videos (default: 8).")
    parser.add_argument("--no-roi", action="store_true", help="Skip deterministic ROI crop (if images are pre-cropped).")
    parser.add_argument("--alpha", type=float, default=0.45, help="Heatmap overlay blend factor (default: 0.45).")
    parser.add_argument("--colormap", type=str, default="inferno", help="Matplotlib colormap name (default: inferno).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for overlays, contact sheet, and JSON.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    configure_strict_fp32(disable_tf32=True)
    device = get_device(args.device)

    folds = (
        None
        if args.folds.strip().lower() == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )
    if args.checkpoint_dir is not None:
        enc_dir = args.checkpoint_dir / "encoders" if (args.checkpoint_dir / "encoders").is_dir() else args.checkpoint_dir
        agg_dir = (
            args.checkpoint_dir / "aggregators" if (args.checkpoint_dir / "aggregators").is_dir() else args.checkpoint_dir
        )
        temps = args.temperatures_json
        if temps is None:
            for cand in (args.checkpoint_dir / "temperatures.json", agg_dir / "temperatures.json"):
                if cand.is_file():
                    temps = cand
                    break
    elif args.encoder_dir is not None and args.aggregator_dir is not None:
        enc_dir, agg_dir, temps = args.encoder_dir, args.aggregator_dir, args.temperatures_json
    else:
        raise ValueError("Provide either --checkpoint-dir or both --encoder-dir and --aggregator-dir.")

    fold_models = load_fold_models(
        encoder_source=enc_dir,
        aggregator_source=agg_dir,
        temperatures=temps,
        folds=folds,
        device=device,
    )
    input_size = int(fold_models[0].input_size)

    pil_images, frame_ids = _load_images_for_gradcam(
        static_dir=args.static_dir,
        images=args.images,
        videos=args.videos,
        budget=args.budget,
        apply_roi=not args.no_roi,
        input_size=input_size,
    )

    transform = get_eval_transform(input_size)
    images_tensor = torch.stack([transform(im) for im in pil_images], dim=0).to(device)

    target_str = str(args.target_class).strip().upper()
    if target_str == "AUTO":
        target_class: int | None = None
    elif target_str in {"0", "AE"}:
        target_class = 0
    elif target_str in {"1", "CE"}:
        target_class = 1
    else:
        raise ValueError(f"Unsupported --target-class value: {args.target_class!r}")

    cams, meta = compute_bag_e2e_gradcam_with_metadata(
        images_tensor=images_tensor,
        fold_models=fold_models,
        target_class=target_class,
    )

    out_dir = ensure_dir(args.output_dir)
    overlay_dir = ensure_dir(out_dir / "overlays")
    per_frame_reports: List[Dict[str, Any]] = []
    valid_ratios: List[float] = []

    for idx, (pil_im, fid, cam_2d) in enumerate(zip(pil_images, frame_ids, cams)):
        overlay_path = overlay_dir / f"{idx:02d}_{Path(fid).stem}_gradcam.png"
        save_gradcam_overlay(pil_im, cam_2d, overlay_path, alpha=args.alpha, colormap=args.colormap)
        sector_stats = compute_active_sector_concentration(pil_im, cam_2d)
        if sector_stats["valid"]:
            valid_ratios.append(float(sector_stats["ratio"]))
        per_frame_reports.append(
            {
                "frame_index": idx,
                "frame_id": fid,
                "attention_weight": (
                    float(meta["mean_attention_weights"][idx])
                    if meta.get("mean_attention_weights")
                    else None
                ),
                "overlay_png": overlay_path.relative_to(out_dir).as_posix(),
                "active_sector": sector_stats,
            }
        )

    weights = meta.get("mean_attention_weights") or [1.0 / len(pil_images)] * len(pil_images)
    attn_summary = compute_attention_concentration(weights)
    contact_sheet_path = save_attention_contact_sheet(
        images=pil_images,
        weights=weights,
        output_path=out_dir / "contact_sheet.png",
        frame_labels=frame_ids,
        title=f"{args.patient_id} | p(CE)={meta['ensemble_ce_probability']:.3f} | target={meta['target_label']}",
        cams=cams,
        cam_alpha=args.alpha,
    )

    report: Dict[str, Any] = {
        "patient_id": args.patient_id,
        "ensemble_ce_probability": meta["ensemble_ce_probability"],
        "predicted_class": "CE" if meta["ensemble_ce_probability"] >= 0.5 else "AE",
        "target_class": meta["target_class"],
        "target_label": meta["target_label"],
        "n_folds": meta["n_folds"],
        "n_frames": meta["n_frames"],
        "attention_concentration": attn_summary,
        "active_sector_ratio_median": float(np.median(valid_ratios)) if valid_ratios else None,
        "active_sector_ratio_mean": float(np.mean(valid_ratios)) if valid_ratios else None,
        "contact_sheet_png": contact_sheet_path.name,
        "frames": per_frame_reports,
    }
    save_json(out_dir / "gradcam_summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
