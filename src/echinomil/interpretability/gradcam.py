"""End-to-end patient-level Swin-T Grad-CAM and active-sector saliency metrics.

Differentiates the patient-level logit margin ``z_pat[c_hat] - z_pat[1 - c_hat]``
(with fixed ensemble predicted class ``c_hat``) through BOTH the 768-dimensional
pooled embedding pathway and the 1-dimensional uncalibrated frame CE probability
pathway back into Swin-T post-LayerNorm ``7 x 7`` spatial token maps.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_ACTIVE_THRESHOLD: int = 18
DEFAULT_MARGIN_PX: int = 34
DEFAULT_MIN_ACTIVE_PIXELS: int = 20


def _unpack_fold_model(item: Any) -> tuple[nn.Module, nn.Module, float]:
    """Extract ``(encoder, aggregator, temperature)`` from a fold model container."""
    if isinstance(item, Mapping):
        encoder = item["encoder"]
        aggregator = item["aggregator"]
        temperature = float(item.get("temperature", 1.0))
        return encoder, aggregator, temperature
    if hasattr(item, "encoder") and hasattr(item, "aggregator"):
        encoder = item.encoder
        aggregator = item.aggregator
        temperature = float(getattr(item, "temperature", 1.0))
        return encoder, aggregator, temperature
    if isinstance(item, (tuple, list)):
        if len(item) == 2:
            return item[0], item[1], 1.0
        if len(item) == 3:
            return item[0], item[1], float(item[2])
    raise TypeError(
        "Each fold_models entry must be a FoldModel-like object (.encoder, .aggregator), "
        "a dict with 'encoder'/'aggregator', or a (encoder, aggregator[, temperature]) tuple"
    )


def _find_swin_module(encoder: nn.Module) -> nn.Module | None:
    """Locate underlying torchvision SwinTransformer module if present."""
    required = ("features", "norm", "permute", "avgpool", "flatten", "head")
    if all(hasattr(encoder, attr) for attr in required):
        return encoder
    for attr_name in ("backbone", "model", "encoder"):
        inner = getattr(encoder, attr_name, None)
        if inner is not None and all(hasattr(inner, attr) for attr in required):
            return inner
    return None


def _forward_bag_from_encoder(
    encoder: nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(spatial_tokens, bag_features, frame_ce_probs)`` with grad enabled on spatial tokens.

    ``spatial_tokens`` has shape ``(N, C, H_t, W_t)`` (``(N, 768, 7, 7)`` for Swin-T)
    and is differentiable through both the pooled embedding and frame CE probability
    pathways into ``bag_features`` of shape ``(N, C + 1)``.
    """
    if hasattr(encoder, "forward_with_spatial_tokens"):
        try:
            out = encoder.forward_with_spatial_tokens(
                x, detach_tokens=True, requires_grad=True
            )
        except TypeError:
            out = encoder.forward_with_spatial_tokens(x.detach().requires_grad_(True))

        if isinstance(out, Mapping):
            fm = out["spatial_tokens"]
            if "bag_features" in out:
                bag = out["bag_features"]
                p_ce = (
                    out["ce_prob"]
                    if "ce_prob" in out
                    else torch.softmax(out["logits"], dim=1)[:, 1]
                )
            else:
                logits_img = out["logits"]
                pooled = out["embedding"] if "embedding" in out else out["embeddings"]
                p_ce_col = torch.softmax(logits_img, dim=1)[:, 1:2]
                bag = torch.cat([pooled, p_ce_col], dim=1)
                p_ce = p_ce_col.squeeze(1)
            return fm, bag, p_ce

        if isinstance(out, (tuple, list)) and len(out) == 3:
            t0, t1, t2 = out
            four_d = [t for t in (t0, t1, t2) if t.ndim == 4]
            two_d = [t for t in (t0, t1, t2) if t.ndim == 2]
            if len(four_d) != 1 or len(two_d) != 2:
                raise RuntimeError(
                    "forward_with_spatial_tokens must return one 4D spatial map and two 2D tensors"
                )
            fm = four_d[0]
            if two_d[0].shape[1] == 2 and two_d[1].shape[1] != 2:
                logits_img, pooled = two_d[0], two_d[1]
            elif two_d[1].shape[1] == 2 and two_d[0].shape[1] != 2:
                pooled, logits_img = two_d[0], two_d[1]
            else:
                logits_img, pooled = two_d[0], two_d[1]
            if fm.shape[-1] == pooled.shape[-1] and fm.shape[1] != pooled.shape[-1]:
                fm = fm.permute(0, 3, 1, 2)
            p_ce_col = torch.softmax(logits_img, dim=1)[:, 1:2]
            bag = torch.cat([pooled, p_ce_col], dim=1)
            return fm, bag, p_ce_col.squeeze(1)

        raise RuntimeError("Unexpected return format from forward_with_spatial_tokens")

    swin = _find_swin_module(encoder)
    if swin is not None:
        with torch.no_grad():
            fm = swin.permute(swin.norm(swin.features(x)))
        fm = fm.detach().requires_grad_(True)
        pooled = swin.flatten(swin.avgpool(fm))
        logits_img = swin.head(pooled)
        p_ce = torch.softmax(logits_img, dim=1)[:, 1:2]
        bag = torch.cat([pooled, p_ce], dim=1)
        return fm, bag, p_ce.squeeze(1)

    raise TypeError(
        "Encoder must implement forward_with_spatial_tokens(x) or be a "
        "torchvision SwinTransformer (or wrap one in .backbone/.model)"
    )


def _forward_aggregator(aggregator: nn.Module, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    out = aggregator(bag)
    if isinstance(out, tuple):
        logits = out[0]
        weights = out[1] if len(out) > 1 else None
    else:
        logits = out
        weights = None
    if logits.ndim == 2 and logits.shape[0] == 1:
        logits = logits.squeeze(0)
    if logits.ndim != 1 or logits.shape[0] != 2:
        raise RuntimeError(f"Expected 2-class patient logits of shape (2,), got {tuple(logits.shape)}")
    return logits, weights


def _module_device(module: nn.Module, fallback: torch.device) -> torch.device:
    for param in module.parameters():
        return param.device
    for buf in module.buffers():
        return buf.device
    return fallback


def compute_bag_e2e_gradcam_with_metadata(
    images_tensor: torch.Tensor,
    fold_models: Sequence[Any],
    target_class: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute end-to-end patient-bag Swin-T Grad-CAM and accompanying metadata.

    Parameters
    ----------
    images_tensor:
        Preprocessed input batch of shape ``(N, 3, H, W)`` (typically ``224 x 224``).
    fold_models:
        Non-empty sequence of fold models (``FoldModel`` objects, dicts, or
        ``(encoder, aggregator[, temperature])`` tuples).
    target_class:
        Fixed target class (``0`` = AE, ``1`` = CE). When ``None``, uses the
        ensemble predicted class ``c_hat = 1 if ensemble_ce_prob >= 0.5 else 0``
        computed across all supplied folds.

    Returns
    -------
    cam_bag:
        Float32 array of shape ``(N, H, W)`` scaled to ``[0, 1]`` with bag maximum ``1.0``
        (or all zeros if gradients vanish).
    metadata:
        Dictionary containing ``target_class``, ``ensemble_ce_probability``,
        ``per_fold_ce_probabilities``, ``mean_attention_weights``, and
        ``per_fold_attention_weights``.
    """
    if not isinstance(images_tensor, torch.Tensor) or images_tensor.ndim != 4:
        raise ValueError("images_tensor must be a 4D torch.Tensor of shape (N, C, H, W)")
    if images_tensor.shape[0] == 0:
        raise ValueError("images_tensor must contain at least one image")
    if not fold_models:
        raise ValueError("fold_models must be non-empty")
    if target_class is not None and int(target_class) not in (0, 1):
        raise ValueError("target_class must be 0 (AE), 1 (CE), or None")

    unpacked = [_unpack_fold_model(item) for item in fold_models]
    n_frames = int(images_tensor.shape[0])
    out_h = int(images_tensor.shape[2])
    out_w = int(images_tensor.shape[3])

    # Pass 1 (always lightweight): evaluate ensemble probabilities & attention weights
    per_fold_ce_probs: list[float] = []
    per_fold_attn: list[list[float]] = []
    for encoder, aggregator, temperature in unpacked:
        enc_was_train = encoder.training
        agg_was_train = aggregator.training
        try:
            encoder.eval()
            aggregator.eval()
            dev = _module_device(encoder, images_tensor.device)
            x_dev = images_tensor.to(dev)
            with torch.no_grad():
                if hasattr(encoder, "extract_769_features"):
                    bag = encoder.extract_769_features(x_dev)
                else:
                    swin = _find_swin_module(encoder)
                    if swin is not None:
                        fm = swin.permute(swin.norm(swin.features(x_dev)))
                        pooled = swin.flatten(swin.avgpool(fm))
                        logits_img = swin.head(pooled)
                        p_ce = torch.softmax(logits_img, dim=1)[:, 1:2]
                        bag = torch.cat([pooled, p_ce], dim=1)
                    else:
                        _, bag, _ = _forward_bag_from_encoder(encoder, x_dev)
                logits_pat, weights = _forward_aggregator(aggregator, bag)
                scaled_prob = float(
                    torch.softmax(logits_pat.double() / float(temperature), dim=0)[1].cpu()
                )
                per_fold_ce_probs.append(scaled_prob)
                if weights is not None:
                    w_np = weights.detach().float().cpu().numpy().reshape(-1)
                    per_fold_attn.append([float(v) for v in w_np])
        finally:
            encoder.train(enc_was_train)
            aggregator.train(agg_was_train)

    ensemble_ce_prob = float(np.mean(per_fold_ce_probs))
    resolved_target = int(target_class) if target_class is not None else int(ensemble_ce_prob >= 0.5)

    # Pass 2: end-to-end bag Grad-CAM for the fixed target class across all folds
    cam_bag_sum = np.zeros((n_frames, out_h, out_w), dtype=np.float32)
    for encoder, aggregator, _ in unpacked:
        enc_was_train = encoder.training
        agg_was_train = aggregator.training
        try:
            encoder.eval()
            aggregator.eval()
            dev = _module_device(encoder, images_tensor.device)
            x_dev = images_tensor.to(dev)
            with torch.enable_grad():
                fm, bag, _ = _forward_bag_from_encoder(encoder, x_dev)
                logits_pat, _ = _forward_aggregator(aggregator, bag)
                score = logits_pat[resolved_target] - logits_pat[1 - resolved_target]
                grads = torch.autograd.grad(score, fm, retain_graph=False, create_graph=False)[0]
                weights_spatial = grads.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((weights_spatial * fm).sum(dim=1))
                cam_up = (
                    F.interpolate(
                        cam.unsqueeze(1),
                        size=(out_h, out_w),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze(1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            bmx = float(cam_up.max())
            if bmx > 1e-8:
                cam_bag_sum += cam_up / bmx
        finally:
            encoder.train(enc_was_train)
            aggregator.train(agg_was_train)

    cam_bag = cam_bag_sum / float(len(unpacked))
    mx = float(cam_bag.max())
    if mx > 1e-8:
        cam_bag = cam_bag / mx

    mean_attn: list[float] | None = None
    if per_fold_attn and len(per_fold_attn) == len(unpacked):
        mean_attn = [float(v) for v in np.mean(np.asarray(per_fold_attn, dtype=np.float64), axis=0)]

    metadata = {
        "target_class": resolved_target,
        "target_label": "CE" if resolved_target == 1 else "AE",
        "ensemble_ce_probability": ensemble_ce_prob,
        "per_fold_ce_probabilities": per_fold_ce_probs,
        "mean_attention_weights": mean_attn,
        "per_fold_attention_weights": per_fold_attn,
        "n_folds": len(unpacked),
        "n_frames": n_frames,
    }
    return cam_bag.astype(np.float32), metadata


def compute_bag_e2e_gradcam(
    images_tensor: torch.Tensor,
    fold_models: Sequence[Any],
    target_class: int | None = None,
) -> np.ndarray:
    """Compute end-to-end patient-level Swin-T Grad-CAM maps of shape ``(N, H, W)``.

    Differentiates ``z_pat[c_hat] - z_pat[1 - c_hat]`` through both the 768-d
    embedding and 1-d uncalibrated frame CE probability pathways into Swin-T
    post-LayerNorm spatial token maps, applies ReLU + bilinear upsampling,
    normalizes each fold bag to ``[0, 1]``, averages across folds, and rescales
    the final bag to maximum ``1.0``.
    """
    cam_bag, _ = compute_bag_e2e_gradcam_with_metadata(
        images_tensor=images_tensor,
        fold_models=fold_models,
        target_class=target_class,
    )
    return cam_bag


def _coerce_gray_array(gray_image: Any, target_shape: tuple[int, int]) -> np.ndarray:
    target_h, target_w = target_shape
    if isinstance(gray_image, Image.Image):
        pil_gray = gray_image.convert("L")
        if pil_gray.size != (target_w, target_h):
            pil_gray = pil_gray.resize((target_w, target_h), Image.Resampling.BILINEAR)
        return np.asarray(pil_gray, dtype=np.float64)

    arr = np.asarray(gray_image)
    if arr.ndim == 3:
        pil_im = Image.fromarray(
            arr.astype(np.uint8) if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8)
        ).convert("L")
        if pil_im.size != (target_w, target_h):
            pil_im = pil_im.resize((target_w, target_h), Image.Resampling.BILINEAR)
        return np.asarray(pil_im, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("gray_image must be a 2D grayscale array, 3D RGB array, or PIL.Image")
    if arr.shape != (target_h, target_w):
        pil_gray = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").resize(
            (target_w, target_h), Image.Resampling.BILINEAR
        )
        return np.asarray(pil_gray, dtype=np.float64)
    return arr.astype(np.float64)


def compute_active_sector_concentration(
    gray_image: Any,
    cam_224: np.ndarray,
    *,
    active_threshold: int = DEFAULT_ACTIVE_THRESHOLD,
    margin_px: int = DEFAULT_MARGIN_PX,
    min_active_pixels: int = DEFAULT_MIN_ACTIVE_PIXELS,
) -> dict[str, Any]:
    """Quantify central vs outer-margin Grad-CAM density inside the active ultrasound sector.

    On a ``224 x 224`` ROI image, ``margin_px=34`` defines the central ``156 x 156``
    region (``[34:190, 34:190]``, 48.5% of image area) versus the outer 34-px margin,
    restricted to active ultrasound pixels with ``gray > active_threshold`` (default 18).
    Returns ``ratio = NaN`` and ``valid = False`` if either active zone has
    ``<= min_active_pixels`` pixels (default 20) or total active saliency is zero.
    """
    cam = np.asarray(cam_224, dtype=np.float64)
    if cam.ndim != 2:
        raise ValueError(f"cam_224 must be 2D, got shape {cam.shape}")
    h, w = cam.shape
    if 2 * margin_px >= min(h, w):
        raise ValueError(f"margin_px ({margin_px}) is too large for map shape {(h, w)}")

    gray = _coerce_gray_array(gray_image, (h, w))
    inner = np.zeros((h, w), dtype=bool)
    inner[margin_px : h - margin_px, margin_px : w - margin_px] = True

    active = gray > float(active_threshold)
    act_in = active & inner
    act_out = active & (~inner)
    n_in = int(act_in.sum())
    n_out = int(act_out.sum())
    active_cam_sum = float(cam[active].sum()) if active.any() else 0.0

    if n_in <= int(min_active_pixels) or n_out <= int(min_active_pixels) or active_cam_sum <= 1e-8:
        return {
            "ratio": float("nan"),
            "mean_inner": float("nan"),
            "mean_outer": float("nan"),
            "active_inner_cam_share": float("nan"),
            "active_inner_area_share": float("nan"),
            "n_active_inner": n_in,
            "n_active_outer": n_out,
            "valid": False,
        }

    mean_in = float(cam[act_in].mean())
    mean_out = float(cam[act_out].mean())
    ratio = float(mean_in / (mean_out + 1e-8))
    cam_share = float(cam[act_in].sum() / active_cam_sum)
    area_share = float(n_in / float(n_in + n_out))

    return {
        "ratio": ratio,
        "mean_inner": mean_in,
        "mean_outer": mean_out,
        "active_inner_cam_share": cam_share,
        "active_inner_area_share": area_share,
        "n_active_inner": n_in,
        "n_active_outer": n_out,
        "valid": True,
    }


def overlay_gradcam_heatmap(
    image_rgb: Any,
    cam_224: np.ndarray,
    *,
    alpha: float = 0.45,
    colormap: str = "inferno",
) -> np.ndarray:
    """Blend a ``[0, 1]`` Grad-CAM heatmap over an RGB ultrasound image.

    Returns a ``uint8`` RGB NumPy array of shape ``(H, W, 3)``.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")
    if isinstance(image_rgb, Image.Image):
        base = np.asarray(image_rgb.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(image_rgb)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"image_rgb must have shape (H, W, 3), got {arr.shape}")
        base = arr.astype(np.float32)
        if base.max() <= 1.0:
            base = base * 255.0

    cam = np.asarray(cam_224, dtype=np.float32)
    if cam.ndim != 2:
        raise ValueError(f"cam_224 must be 2D, got shape {cam.shape}")
    h, w = int(base.shape[0]), int(base.shape[1])
    if cam.shape != (h, w):
        cam_pil = Image.fromarray(np.clip(cam, 0.0, 1.0), mode="F").resize(
            (w, h), Image.Resampling.BILINEAR
        )
        cam = np.asarray(cam_pil, dtype=np.float32)

    cam_clipped = np.clip(cam, 0.0, 1.0)
    cmap = matplotlib.colormaps[colormap]
    heat_rgb = (cmap(cam_clipped)[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - float(alpha)) * base + float(alpha) * heat_rgb
    return np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)


def save_gradcam_overlay(
    image_rgb: Any,
    cam_224: np.ndarray,
    output_path: str | Path,
    *,
    alpha: float = 0.45,
    colormap: str = "inferno",
) -> Path:
    """Save a Grad-CAM heatmap overlay image to disk and return the saved path."""
    overlay = overlay_gradcam_heatmap(image_rgb, cam_224, alpha=alpha, colormap=colormap)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay, mode="RGB").save(out)
    return out
