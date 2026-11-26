"""Deterministic ultrasound ROI cropping and torchvision transforms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ROIConfig:
    """Parameters governing deterministic ultrasound sector ROI extraction."""

    black_threshold: int = 18
    top_ignore_ratio: float = 0.06
    left_ignore_ratio: float = 0.14
    right_ignore_ratio: float = 0.14
    bottom_ignore_ratio: float = 0.02
    pad_ratio: float = 0.08
    min_area_ratio: float = 0.08

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ROI_CONFIG = ROIConfig()


def _to_pil_rgb(image: Image.Image | np.ndarray, *, bgr_input: bool = False) -> Image.Image:
    """Normalize a PIL image or NumPy array (grayscale, RGB, or BGR) to PIL RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.uint8), mode="L")
        return pil.convert("RGB")
    if arr.ndim == 3 and arr.shape[2] == 3:
        if bgr_input:
            arr = arr[..., ::-1]
        return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGB")
    if arr.ndim == 3 and arr.shape[2] == 4:
        if bgr_input:
            arr = arr[..., [2, 1, 0, 3]]
        return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="RGBA").convert("RGB")
    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def estimate_roi_box(
    image: Image.Image | np.ndarray,
    *,
    black_threshold: int = 18,
    top_ignore_ratio: float = 0.06,
    left_ignore_ratio: float = 0.14,
    right_ignore_ratio: float = 0.14,
    bottom_ignore_ratio: float = 0.02,
    pad_ratio: float = 0.08,
    min_area_ratio: float = 0.08,
    bgr_input: bool = False,
) -> tuple[int, int, int, int, str]:
    """Estimate the deterministic ultrasound imaging-sector bounding box.

    Matches the manuscript preprocessing parameters exactly: excludes peripheral
    annotation margins, thresholds pixels above ``black_threshold`` inside the
    central safe window, expands by ``pad_ratio`` clamped to the safe window, and
    falls back to the safe window when active foreground area is below
    ``min_area_ratio``.

    Returns:
        Tuple ``(x1, y1, x2, y2, status)`` where ``status`` is ``"roi"``,
        ``"fallback_safe_window"``, or ``"fallback_invalid_box"``.
    """
    pil_rgb = _to_pil_rgb(image, bgr_input=bgr_input)
    arr = np.asarray(pil_rgb.convert("L"))
    h, w = arr.shape

    top = int(h * top_ignore_ratio)
    left = int(w * left_ignore_ratio)
    right = int(w * (1.0 - right_ignore_ratio))
    bottom = int(h * (1.0 - bottom_ignore_ratio))

    mask = arr > black_threshold
    safe_mask = np.zeros_like(mask, dtype=bool)
    safe_mask[top:bottom, left:right] = mask[top:bottom, left:right]

    ys, xs = np.where(safe_mask)
    min_area = h * w * min_area_ratio
    if len(xs) < min_area:
        return left, top, right, bottom, "fallback_safe_window"

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = int((x2 - x1) * pad_ratio)
    pad_y = int((y2 - y1) * pad_ratio)

    # Clamp inside the central imaging-safe window to exclude side labels and depth scales.
    x1 = max(left, x1 - pad_x)
    x2 = min(right, x2 + pad_x)
    y1 = max(top, y1 - pad_y)
    y2 = min(bottom, y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        return left, top, right, bottom, "fallback_invalid_box"
    return x1, y1, x2, y2, "roi"


def crop_ultrasound_roi(
    image: Image.Image | np.ndarray,
    *,
    input_size: int | None = None,
    bgr_input: bool = False,
    black_threshold: int = 18,
    top_ignore_ratio: float = 0.06,
    left_ignore_ratio: float = 0.14,
    right_ignore_ratio: float = 0.14,
    bottom_ignore_ratio: float = 0.02,
    pad_ratio: float = 0.08,
    min_area_ratio: float = 0.08,
    return_meta: bool = False,
) -> Image.Image | tuple[Image.Image, dict[str, Any]]:
    """Crop the deterministic ultrasound ROI and optionally resize to ``input_size``.

    Args:
        image: Input PIL image or NumPy array (grayscale, RGB, or BGR).
        input_size: Optional square output resolution (e.g., 224 for Swin-T).
        bgr_input: Set True when passing OpenCV BGR NumPy arrays.
        return_meta: When True, returns ``(cropped_image, metadata_dict)``.
    """
    pil_rgb = _to_pil_rgb(image, bgr_input=bgr_input)
    orig_w, orig_h = pil_rgb.size
    x1, y1, x2, y2, status = estimate_roi_box(
        pil_rgb,
        black_threshold=black_threshold,
        top_ignore_ratio=top_ignore_ratio,
        left_ignore_ratio=left_ignore_ratio,
        right_ignore_ratio=right_ignore_ratio,
        bottom_ignore_ratio=bottom_ignore_ratio,
        pad_ratio=pad_ratio,
        min_area_ratio=min_area_ratio,
    )
    crop = pil_rgb.crop((x1, y1, x2, y2))
    if input_size is not None:
        size = int(input_size)
        crop = crop.resize((size, size), Image.Resampling.BILINEAR)

    if not return_meta:
        return crop

    meta = {
        "roi_box": (x1, y1, x2, y2),
        "roi_box_str": f"{x1},{y1},{x2},{y2}",
        "roi_status": status,
        "original_size": (orig_w, orig_h),
        "cropped_size": crop.size,
    }
    return crop, meta


def preprocess_image_file(
    src_path: str | Path,
    dst_path: str | Path | None = None,
    *,
    input_size: int | None = None,
    overwrite: bool = True,
    black_threshold: int = 18,
    top_ignore_ratio: float = 0.06,
    left_ignore_ratio: float = 0.14,
    right_ignore_ratio: float = 0.14,
    bottom_ignore_ratio: float = 0.02,
    pad_ratio: float = 0.08,
    min_area_ratio: float = 0.08,
) -> dict[str, Any]:
    """Load an ultrasound image file, apply deterministic ROI crop, and optionally save it."""
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source image not found: {src}")

    with Image.open(src) as im:
        cropped, meta = crop_ultrasound_roi(
            im.convert("RGB"),
            input_size=input_size,
            black_threshold=black_threshold,
            top_ignore_ratio=top_ignore_ratio,
            left_ignore_ratio=left_ignore_ratio,
            right_ignore_ratio=right_ignore_ratio,
            bottom_ignore_ratio=bottom_ignore_ratio,
            pad_ratio=pad_ratio,
            min_area_ratio=min_area_ratio,
            return_meta=True,
        )

    output_str = ""
    if dst_path is not None:
        dst = Path(dst_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if overwrite or not dst.exists():
            cropped.save(dst)
        output_str = str(dst)

    return {
        "source_path": str(src),
        "output_path": output_str,
        **meta,
    }


def get_train_transform(input_size: int = 224) -> transforms.Compose:
    """Return Stage-1 training augmentation pipeline matching the manuscript."""
    size = int(input_size)
    return transforms.Compose([
        transforms.RandomResizedCrop((size, size), scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def get_eval_transform(input_size: int = 224) -> transforms.Compose:
    """Return deterministic evaluation and inference image transform."""
    size = int(input_size)
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
