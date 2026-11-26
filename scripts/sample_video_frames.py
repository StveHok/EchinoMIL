#!/usr/bin/env python3
"""Sequentially decode ultrasound sweep videos and sample deterministic 1/2/4/8/16-frame sets."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from echinomil.data.video import (
    DEFAULT_INPUT_SIZE,
    DUPLICATE_DHASH_MAX,
    DUPLICATE_PHASH_MAX,
    MIN_GRAYSCALE_STD,
    SUPPORTED_BUDGETS,
    sample_video_budgets,
    sample_video_frames,
    verify_sequential_vs_seek,
)
from echinomil.utils import ensure_dir, parse_label, save_json


def _parse_budgets(text: str) -> List[int]:
    budgets = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not budgets or any(b <= 0 for b in budgets):
        raise ValueError(f"Invalid budgets specification: {text!r}")
    return budgets


def run_sample_video_manifest(
    video_manifest_csv: Path,
    output_dir: Path,
    *,
    budgets: Sequence[int] = SUPPORTED_BUDGETS,
    phase: float | None = None,
    input_size: int = DEFAULT_INPUT_SIZE,
    min_grayscale_std: float = MIN_GRAYSCALE_STD,
    duplicate_dhash_max: int = DUPLICATE_DHASH_MAX,
    duplicate_phash_max: int = DUPLICATE_PHASH_MAX,
    base_dir: Path | None = None,
    verify_sequential: bool = False,
) -> Dict[str, Any]:
    """Decode patient sweep videos sequentially, save sampled ROI PNGs, and write manifest."""
    out_root = ensure_dir(output_dir)
    frames_root = ensure_dir(out_root / "frames")
    src_base = base_dir if base_dir is not None else video_manifest_csv.parent

    with video_manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Video manifest is empty: {video_manifest_csv}")

    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["patient_id"]).strip()].append(row)

    manifest_out_rows: List[Dict[str, Any]] = []
    patient_summaries: List[Dict[str, Any]] = []
    seek_checks: List[Dict[str, Any]] = []

    for pid in sorted(grouped):
        p_rows = sorted(grouped[pid], key=lambda r: int(r.get("clip_order", 0) or 0))
        raw_label = str(p_rows[0].get("label", "")).strip()
        label_val: Any = parse_label(raw_label) if raw_label else ""

        video_paths: List[Path] = []
        for r in p_rows:
            for part in str(r["video_path"]).split(";"):
                part = part.strip()
                if not part:
                    continue
                vp = Path(part)
                video_paths.append(vp if vp.is_absolute() else (src_base / vp).resolve())

        if phase is None:
            budget_results = sample_video_budgets(
                video_paths,
                budgets=budgets,
                input_size=int(input_size),
                min_grayscale_std=float(min_grayscale_std),
                duplicate_dhash_max=int(duplicate_dhash_max),
                duplicate_phash_max=int(duplicate_phash_max),
            )
        else:
            budget_results = {
                int(b): sample_video_frames(
                    video_paths,
                    budget=int(b),
                    phase=float(phase),
                    input_size=int(input_size),
                    min_grayscale_std=float(min_grayscale_std),
                    duplicate_dhash_max=int(duplicate_dhash_max),
                    duplicate_phash_max=int(duplicate_phash_max),
                )
                for b in budgets
            }

        saved_counts: Dict[str, int] = {}
        first_indices: List[int] = []
        for budget in budgets:
            res = budget_results[int(budget)]
            saved_counts[f"k{int(budget)}"] = int(res["n_selected"])
            b_dir = ensure_dir(frames_root / pid / f"k{int(budget)}")
            for rank_idx, frame in enumerate(res["frames"]):
                g_idx = int(frame["global_frame_index"])
                if not first_indices:
                    first_indices.append(int(frame["frame_index"]))
                img_path = b_dir / f"{pid}_k{int(budget)}_r{rank_idx:02d}_f{g_idx:05d}.png"
                frame["image"].save(img_path)
                manifest_out_rows.append(
                    {
                        "patient_id": pid,
                        "label": label_val,
                        "budget": int(budget),
                        "frame_rank": rank_idx,
                        "global_frame_index": g_idx,
                        "image_path": img_path.relative_to(out_root).as_posix(),
                        "roi_gray_std": round(float(frame["grayscale_std"]), 4),
                    }
                )

        if verify_sequential and video_paths:
            sample_check_idx = sorted(set(first_indices[:4] or [0]))
            seek_checks.append(
                {
                    "patient_id": pid,
                    **verify_sequential_vs_seek(video_paths[0], sample_check_idx),
                }
            )

        patient_summaries.append(
            {
                "patient_id": pid,
                "n_clips": len(video_paths),
                "total_decoded_frames": int(budget_results[int(budgets[0])]["total_decoded_frames"]),
                "selected_counts": saved_counts,
            }
        )

    out_csv = out_root / "video_frames_manifest.csv"
    fieldnames = [
        "patient_id",
        "label",
        "budget",
        "frame_rank",
        "global_frame_index",
        "image_path",
        "roi_gray_std",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(manifest_out_rows)

    summary: Dict[str, Any] = {
        "n_patients": len(grouped),
        "budgets": [int(b) for b in budgets],
        "phase": phase,
        "total_extracted_rows": len(manifest_out_rows),
        "manifest_csv": out_csv.name,
        "patients": patient_summaries,
    }
    if verify_sequential:
        summary["sequential_vs_seek_checks"] = seek_checks
    save_json(out_root / "video_sampling_summary.json", summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sequentially decode sweep videos and extract deterministic ROI-cropped frame budgets."
    )
    parser.add_argument("--video-manifest", type=Path, required=True, help="De-identified video manifest CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for sampled PNGs and manifest.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional base directory for relative video paths.")
    parser.add_argument(
        "--budgets",
        type=str,
        default="1,2,4,8,16",
        help="Comma-separated frame budgets (default: 1,2,4,8,16).",
    )
    parser.add_argument(
        "--phase",
        type=float,
        default=None,
        help="Optional phase shift in (-0.5, 0.5), e.g., -0.25, 0.0, 0.25. Omit for primary protocol.",
    )
    parser.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE, help="Output ROI size (default: 224).")
    parser.add_argument(
        "--min-grayscale-std",
        type=float,
        default=MIN_GRAYSCALE_STD,
        help="Minimum ROI grayscale SD quality floor (default: 5.0).",
    )
    parser.add_argument(
        "--verify-sequential",
        action="store_true",
        help="Compare sequential decoding vs random seeking on the first clip per patient.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = run_sample_video_manifest(
        video_manifest_csv=args.video_manifest,
        output_dir=args.output_dir,
        budgets=_parse_budgets(args.budgets),
        phase=args.phase,
        input_size=args.input_size,
        min_grayscale_std=args.min_grayscale_std,
        base_dir=args.base_dir,
        verify_sequential=args.verify_sequential,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
