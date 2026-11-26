"""Attention concentration metrics and patient-level attention contact sheets."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def compute_attention_concentration(
    weights: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute within-patient gated-attention concentration statistics.

    Returns normalized Shannon entropy ``H / ln(N)`` (for ``N >= 2``, ``NaN``
    for single-instance bags), maximum attention weight, ``max / uniform``
    (``N * max``), and ``max / min`` ratio.
    """
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("weights must be a non-empty 1D array")
    if not np.isfinite(arr).all():
        raise ValueError("weights must contain only finite values")
    if (arr < 0.0).any():
        raise ValueError("weights must be non-negative")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("weights must have a strictly positive sum")

    w = arr / total
    n = int(len(w))
    max_w = float(np.max(w))
    min_w = float(np.min(w))
    max_over_uniform = float(n * max_w)
    max_over_min = float(max_w / min_w) if min_w > 0.0 else float("inf")
    if n >= 2:
        norm_entropy = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))) / np.log(n))
    else:
        norm_entropy = float("nan")

    return {
        "n_instances": n,
        "normalized_entropy": norm_entropy,
        "max_weight": max_w,
        "min_weight": min_w,
        "max_over_uniform": max_over_uniform,
        "max_over_min": max_over_min,
    }


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _coerce_pil_rgb(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, (str, Path)):
        with Image.open(item) as im:
            return im.convert("RGB")
    arr = np.asarray(item)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def save_attention_contact_sheet(
    images: Sequence[Any],
    weights: Sequence[float] | np.ndarray,
    output_path: str | Path,
    *,
    frame_probs: Sequence[float] | None = None,
    frame_labels: Sequence[str] | None = None,
    title: str | None = None,
    max_images: int = 6,
    cols: int = 3,
    thumb_size: int = 220,
    cams: Sequence[np.ndarray] | np.ndarray | None = None,
    cam_alpha: float = 0.45,
) -> Path:
    """Render and save a ranked patient-level attention contact sheet PNG.

    Instances are ordered by descending attention weight and rendered without
    exposing local file system paths.
    """
    n_items = len(images)
    w = np.asarray(weights, dtype=np.float64)
    if n_items == 0 or w.ndim != 1 or len(w) != n_items:
        raise ValueError("images and weights must be non-empty and have matching length")
    if frame_probs is not None and len(frame_probs) != n_items:
        raise ValueError("frame_probs length must match images length")
    if frame_labels is not None and len(frame_labels) != n_items:
        raise ValueError("frame_labels length must match images length")
    if cams is not None and len(cams) != n_items:
        raise ValueError("cams length must match images length")

    from echinomil.interpretability.gradcam import overlay_gradcam_heatmap

    order = np.argsort(-w, kind="mergesort")[: max(1, int(max_images))]
    n_show = len(order)
    n_cols = max(1, min(int(cols), n_show))
    n_rows = (n_show + n_cols - 1) // n_cols

    pad = 14
    label_h = 46
    header_h = 54 if title else 16
    width = n_cols * thumb_size + (n_cols + 1) * pad
    height = header_h + n_rows * (thumb_size + label_h + pad) + pad

    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    title_font = _load_font(17)
    caption_font = _load_font(13)

    if title:
        draw.text((pad, pad), title, fill=(31, 42, 51), font=title_font)

    for tile_idx, orig_idx in enumerate(order):
        r = tile_idx // n_cols
        c = tile_idx % n_cols
        x = pad + c * (thumb_size + pad)
        y = header_h + r * (thumb_size + label_h + pad)

        pil_im = _coerce_pil_rgb(images[int(orig_idx)])
        if cams is not None:
            overlaid = overlay_gradcam_heatmap(
                np.asarray(pil_im, dtype=np.uint8),
                np.asarray(cams[int(orig_idx)], dtype=np.float32),
                alpha=cam_alpha,
            )
            pil_im = Image.fromarray(overlaid, mode="RGB")

        pil_im.thumbnail((thumb_size, thumb_size), Image.Resampling.BILINEAR)
        tile = Image.new("RGB", (thumb_size, thumb_size), (245, 245, 245))
        tile.paste(pil_im, ((thumb_size - pil_im.width) // 2, (thumb_size - pil_im.height) // 2))
        sheet.paste(tile, (x, y))

        label_tag = (
            str(frame_labels[int(orig_idx)])
            if frame_labels is not None
            else f"Frame {int(orig_idx) + 1}"
        )
        line1 = f"#{tile_idx + 1} {label_tag} | attn {w[int(orig_idx)]:.3f}"
        if frame_probs is not None:
            line2 = f"img p(CE) {float(frame_probs[int(orig_idx)]):.3f}"
            caption = f"{line1}\n{line2}"
        else:
            caption = line1
        draw.text((x, y + thumb_size + 4), caption, fill=(31, 42, 51), font=caption_font)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out
