"""Synthetic ultrasound-like static image and sweep video cohort generator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from echinomil.utils import ensure_dir, label_to_name, save_json


def _sector_mask(height: int, width: int) -> np.ndarray:
    """Create a realistic fan-shaped ultrasound imaging sector mask."""
    yy, xx = np.mgrid[0:height, 0:width]
    cx = width * 0.5
    cy = height * 0.04
    dx = xx - cx
    dy = yy - cy
    radius = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dx, np.maximum(dy, 1e-6))
    r_min = height * 0.10
    r_max = height * 0.90
    in_sector = (dy > 0) & (radius >= r_min) & (radius <= r_max) & (np.abs(angle) <= 0.62)
    return in_sector


def generate_synthetic_ultrasound_frame(
    rng: np.random.Generator,
    label: int,
    *,
    width: int = 320,
    height: int = 240,
    frame_shift_x: float = 0.0,
    frame_shift_y: float = 0.0,
    sweep_phase: float = 0.0,
) -> np.ndarray:
    """Generate a synthetic RGB ultrasound-like B-mode frame with subtle class cues.

    - Label 0 (AE): heterogeneous infiltrative echogenic/hypoechoic multivesicular foci.
    - Label 1 (CE): well-circumscribed round anechoic cystic lesion with bright posterior rim.
    """
    sector = _sector_mask(height, width)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Background hepatic parenchyma texture with depth attenuation, sweep variation, and speckle.
    phase = float(sweep_phase)
    depth_profile = (
        115.0
        - 38.0 * (yy / float(height))
        + 18.0 * np.sin(2.0 * np.pi * (xx / float(width) + phase))
        + 14.0 * np.cos(2.0 * np.pi * (yy / float(height) - 1.5 * phase))
    )
    speckle = rng.normal(loc=0.0, scale=18.0, size=(height, width)).astype(np.float32)
    smooth_var = cv2.GaussianBlur(
        rng.normal(loc=0.0, scale=16.0, size=(height, width)).astype(np.float32),
        (15, 15),
        4.0,
    )
    img = depth_profile + speckle + smooth_var

    # Subtle class-correlated lesion morphology shifted slightly per frame/sweep step.
    cx = width * 0.50 + float(frame_shift_x)
    cy = height * 0.52 + float(frame_shift_y)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    if int(label) == 1:
        # CE: smooth anechoic cyst + subtle bright outer capsule + posterior enhancement.
        radius = min(height, width) * 0.14
        cyst_interior = dist <= radius
        capsule = (dist > radius * 0.92) & (dist <= radius * 1.12)
        posterior = (yy > cy + radius * 0.6) & (np.abs(xx - cx) < radius * 0.9)
        img[cyst_interior] = img[cyst_interior] * 0.28 + 10.0
        img[capsule] += 42.0
        img[posterior] += 18.0
    else:
        # AE: irregular heterogeneous echogenic mass with small internal hypoechoic foci.
        radius = min(height, width) * 0.16
        irregular = dist <= (radius * (1.0 + 0.18 * np.sin(3.0 * np.arctan2(yy - cy, xx - cx))))
        img[irregular] += 34.0 + rng.normal(0.0, 22.0, size=irregular.sum()).astype(np.float32)
        for dx_off, dy_off, r_sub in ((-14, -8, 6), (12, 7, 5), (-4, 13, 5)):
            sub_dist = np.sqrt((xx - (cx + dx_off)) ** 2 + (yy - (cy + dy_off)) ** 2)
            img[sub_dist <= r_sub] -= 32.0

    img = np.clip(img, 0.0, 255.0)
    canvas = np.zeros((height, width), dtype=np.uint8)
    canvas[sector] = img[sector].astype(np.uint8)

    # Synthetic scanner border ticks outside the central safe window (removed by ROI crop).
    canvas[4:10, 8:42] = 180
    canvas[20:height - 20 : 18, width - 12 : width - 6] = 200

    return np.stack([canvas, canvas, canvas], axis=-1)


def _write_synthetic_video(
    output_path: Path,
    rng: np.random.Generator,
    label: int,
    *,
    n_frames: int = 64,
    fps: float = 15.0,
    width: int = 320,
    height: int = 240,
) -> None:
    """Write a synthetic sweep video clip using OpenCV MP4 writer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (int(width), int(height)))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter for {output_path}")
    try:
        for frame_idx in range(int(n_frames)):
            t = frame_idx / max(1.0, float(n_frames - 1))
            shift_x = (t - 0.5) * 56.0
            shift_y = np.sin(2.0 * np.pi * t) * 22.0
            frame_rgb = generate_synthetic_ultrasound_frame(
                rng,
                label,
                width=width,
                height=height,
                frame_shift_x=shift_x,
                frame_shift_y=shift_y,
                sweep_phase=t * 1.5,
            )
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def generate_synthetic_cohort(
    output_dir: str | Path,
    *,
    n_patients: int = 30,
    min_frames: int = 2,
    max_frames: int = 6,
    n_video_patients: int = 6,
    video_frames: int = 64,
    video_fps: float = 15.0,
    width: int = 320,
    height: int = 240,
    seed: int = 44,
) -> dict[str, Any]:
    """Generate a reproducible synthetic de-identified ultrasound static & video cohort.

    Creates:
    - ``static_images/<patient_id>/*.png``
    - ``static_manifest.csv`` (``patient_id,label,image_path,accession_id,acquisition_batch``)
    - ``videos/<patient_id>.mp4``
    - ``video_manifest.csv`` (``patient_id,label,video_path``)
    - ``summary.json``
    """
    out_root = ensure_dir(output_dir)
    static_dir = ensure_dir(out_root / "static_images")
    video_dir = ensure_dir(out_root / "videos")
    rng = np.random.default_rng(int(seed))

    n_patients = int(n_patients)
    n_video_patients = min(int(n_video_patients), n_patients)
    static_rows: list[dict[str, Any]] = []
    video_rows: list[dict[str, Any]] = []

    for idx in range(n_patients):
        patient_id = f"SYN_P{idx + 1:03d}"
        label = idx % 2
        label_name = label_to_name(label)
        batch = "batch_A" if (idx // 2) % 2 == 0 else "batch_B"
        # Pair the first two AE patients under one shared accession to exercise indivisible units.
        if idx in (0, 2):
            accession_id = "ACC_SHARED_001"
        else:
            accession_id = f"ACC_{idx + 1:04d}"

        n_frames = int(rng.integers(int(min_frames), int(max_frames) + 1))
        patient_img_dir = ensure_dir(static_dir / patient_id)
        for frame_idx in range(n_frames):
            shift_x = float(rng.uniform(-20.0, 20.0))
            shift_y = float(rng.uniform(-14.0, 14.0))
            frame_rgb = generate_synthetic_ultrasound_frame(
                rng,
                label,
                width=width,
                height=height,
                frame_shift_x=shift_x,
                frame_shift_y=shift_y,
            )
            img_path = patient_img_dir / f"{patient_id}_F{frame_idx + 1:02d}.png"
            Image.fromarray(frame_rgb, mode="RGB").save(img_path)
            static_rows.append({
                "patient_id": patient_id,
                "label": label_name,
                "image_path": img_path.relative_to(out_root).as_posix(),
                "accession_id": accession_id,
                "acquisition_batch": batch,
            })

        if idx < n_video_patients:
            vid_path = video_dir / f"{patient_id}.mp4"
            _write_synthetic_video(
                vid_path,
                rng,
                label,
                n_frames=video_frames,
                fps=video_fps,
                width=width,
                height=height,
            )
            video_rows.append({
                "patient_id": patient_id,
                "label": label_name,
                "video_path": vid_path.relative_to(out_root).as_posix(),
            })

    static_manifest = out_root / "static_manifest.csv"
    with static_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["patient_id", "label", "image_path", "accession_id", "acquisition_batch"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(static_rows)

    video_manifest = out_root / "video_manifest.csv"
    with video_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["patient_id", "label", "video_path"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(video_rows)

    summary = {
        "output_dir": str(out_root),
        "static_manifest": str(static_manifest),
        "video_manifest": str(video_manifest),
        "n_patients": n_patients,
        "n_static_images": len(static_rows),
        "n_video_patients": len(video_rows),
        "seed": int(seed),
    }
    save_json(out_root / "summary.json", summary)
    return summary
