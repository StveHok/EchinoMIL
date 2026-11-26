"""End-to-end partial encoder fine-tuning MIL model (last_block / last_stage ablations)."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from torchvision.models.swin_transformer import SwinTransformer, SwinTransformerBlock

from echinomil.models.aggregators import GatedAttentionMIL
from echinomil.models.encoders import EchinoEncoder


PARTIAL_FINETUNE_VARIANTS = ("last_block", "last_stage")

_VARIANT_ALIASES = {
    "last_block": "last_block",
    "last_block_partial_mil": "last_block",
    "last_stage": "last_stage",
    "last_stage_partial_mil": "last_stage",
}


def canonical_partial_variant(variant: str) -> str:
    """Normalize partial fine-tuning variant names."""
    key = str(variant).strip().lower()
    if key not in _VARIANT_ALIASES:
        raise ValueError(
            f"Unsupported partial fine-tuning variant {variant!r}. "
            f"Supported: {PARTIAL_FINETUNE_VARIANTS}"
        )
    return _VARIANT_ALIASES[key]


def _unwrap_swin_backbone(encoder: EchinoEncoder | SwinTransformer) -> SwinTransformer:
    backbone = encoder.backbone if isinstance(encoder, EchinoEncoder) else encoder
    if not isinstance(backbone, SwinTransformer):
        raise RuntimeError("PartialFineTuneMIL requires a torchvision SwinTransformer backbone.")
    if not isinstance(backbone.features, nn.Sequential) or len(backbone.features) != 8:
        raise RuntimeError("Expected Swin-T features Sequential of length 8.")
    stage = backbone.features[7]
    if not isinstance(stage, nn.Sequential) or len(stage) != 2:
        raise RuntimeError("Expected Swin-T final stage features[7] with 2 blocks.")
    if not all(isinstance(block, SwinTransformerBlock) for block in stage):
        raise RuntimeError("Expected SwinTransformerBlock modules inside features[7].")
    if not isinstance(backbone.norm, nn.LayerNorm):
        raise RuntimeError("Expected Swin-T terminal LayerNorm.")
    return backbone


def configure_swin_trainable_scope(
    encoder: EchinoEncoder | SwinTransformer,
    variant: str = "last_block",
) -> dict[str, Any]:
    """Freeze Swin-T except the audited last block (or last stage) plus terminal LayerNorm.

    The image-level classification head always remains strictly frozen.
    """
    canonical = canonical_partial_variant(variant)
    backbone = _unwrap_swin_backbone(encoder)
    stage = backbone.features[7]
    norm = backbone.norm

    for param in backbone.parameters():
        param.requires_grad = False

    selected_modules = (stage[1], norm) if canonical == "last_block" else (stage, norm)
    selected_ids = {id(p) for m in selected_modules for p in m.parameters()}
    if not selected_ids:
        raise RuntimeError("No encoder parameters selected for partial fine-tuning.")

    for param in backbone.parameters():
        if id(param) in selected_ids:
            param.requires_grad = True

    named_params = dict(backbone.named_parameters())
    trainable_names = [name for name, p in named_params.items() if p.requires_grad]
    frozen_names = [name for name, p in named_params.items() if not p.requires_grad]
    if any(p.requires_grad for p in backbone.head.parameters()):
        raise RuntimeError("Swin-T image classification head must remain frozen during partial MIL.")

    return {
        "variant": canonical,
        "encoder_total_parameters": sum(p.numel() for p in backbone.parameters()),
        "encoder_trainable_parameters": sum(named_params[n].numel() for n in trainable_names),
        "encoder_trainable_names": trainable_names,
        "encoder_frozen_names": frozen_names,
    }


def frozen_encoder_state_sha256(
    encoder: EchinoEncoder | SwinTransformer,
    trainable_parameter_names: Sequence[str],
) -> str:
    """Hash all frozen encoder tensors to audit that frozen weights never drift."""
    backbone = _unwrap_swin_backbone(encoder)
    trainable_set = set(trainable_parameter_names)
    known_params = {name for name, _ in backbone.named_parameters()}
    unknown = trainable_set - known_params
    if unknown:
        raise ValueError(f"Unknown trainable parameter names: {sorted(unknown)}")

    digest = hashlib.sha256()
    for name, tensor in backbone.state_dict().items():
        if name in trainable_set:
            continue
        val = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(val.dtype).encode("ascii"))
        digest.update(np.asarray(val.shape, dtype=np.int64).tobytes())
        digest.update(val.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def encoder_delta_state_dict(
    encoder: EchinoEncoder | SwinTransformer,
    trainable_parameter_names: Sequence[str],
) -> dict[str, torch.Tensor]:
    """Extract only the unfrozen Swin-T delta parameter tensors."""
    backbone = _unwrap_swin_backbone(encoder)
    named = dict(backbone.named_parameters())
    missing = set(trainable_parameter_names) - set(named)
    if missing:
        raise ValueError(f"Unknown trainable parameter names: {sorted(missing)}")
    return {name: named[name].detach().cpu().clone() for name in trainable_parameter_names}


def apply_encoder_delta_state_dict(
    encoder: EchinoEncoder | SwinTransformer,
    delta_state: dict[str, torch.Tensor],
    expected_parameter_names: Sequence[str],
) -> None:
    """Strictly overlay audited unfrozen Swin-T delta weights onto a loaded encoder."""
    backbone = _unwrap_swin_backbone(encoder)
    expected = set(expected_parameter_names)
    actual = set(delta_state)
    if actual != expected:
        raise ValueError(
            f"Encoder delta parameter mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    named = dict(backbone.named_parameters())
    with torch.no_grad():
        for name in sorted(expected):
            src = torch.as_tensor(delta_state[name], dtype=named[name].dtype, device=named[name].device)
            if src.shape != named[name].shape:
                raise ValueError(f"Shape mismatch for parameter {name}: {src.shape} vs {named[name].shape}")
            named[name].copy_(src)


class PartialFineTuneMIL(nn.Module):
    """End-to-end Swin-T + GatedAttentionMIL model with audited partial encoder unfreezing.

    Supports ``variant="last_block"`` (unfreezes ``features[7][1]`` + ``norm``) and
    ``variant="last_stage"`` (unfreezes ``features[7]`` + ``norm``), matching SI Table 12.
    """

    def __init__(
        self,
        encoder: EchinoEncoder,
        aggregator: GatedAttentionMIL,
        *,
        variant: str = "last_block",
        max_frames_per_forward: int = 8,
    ):
        super().__init__()
        if not isinstance(encoder, EchinoEncoder) or encoder.backbone_name != "swin_t":
            raise ValueError("PartialFineTuneMIL requires a Swin-T EchinoEncoder.")
        if int(max_frames_per_forward) < 1:
            raise ValueError("max_frames_per_forward must be at least 1.")

        self.encoder = encoder
        self.aggregator = aggregator
        self.variant = canonical_partial_variant(variant)
        self.max_frames_per_forward = int(max_frames_per_forward)
        self.trainable_audit = configure_swin_trainable_scope(self.encoder, self.variant)
        for param in self.aggregator.parameters():
            param.requires_grad = True

    def set_train_mode(self) -> None:
        """Keep frozen Swin-T blocks in eval mode while training only the unfrozen scope + MIL."""
        backbone = _unwrap_swin_backbone(self.encoder)
        backbone.eval()
        if self.variant == "last_block":
            backbone.features[7][1].train()
        else:
            backbone.features[7].train()
        backbone.norm.train()
        self.aggregator.train()

    def build_optimizer(
        self,
        *,
        encoder_lr: float = 5e-6,
        aggregator_lr: float = 1e-4,
        encoder_weight_decay: float = 1e-3,
        aggregator_weight_decay: float = 1e-4,
    ) -> tuple[torch.optim.AdamW, dict[str, Any]]:
        """Build differential-LR AdamW optimizer over audited encoder + aggregator parameters."""
        audit = configure_swin_trainable_scope(self.encoder, self.variant)
        for param in self.aggregator.parameters():
            param.requires_grad = True
        enc_params = [p for p in self.encoder.parameters() if p.requires_grad]
        agg_params = [p for p in self.aggregator.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": enc_params, "lr": float(encoder_lr), "weight_decay": float(encoder_weight_decay)},
            {"params": agg_params, "lr": float(aggregator_lr), "weight_decay": float(aggregator_weight_decay)},
        ])
        audit.update({
            "aggregator_total_parameters": sum(p.numel() for p in self.aggregator.parameters()),
            "aggregator_trainable_parameters": sum(p.numel() for p in agg_params),
            "aggregator_trainable_names": [
                name for name, p in self.aggregator.named_parameters() if p.requires_grad
            ],
        })
        self.trainable_audit = audit
        return optimizer, audit

    def forward(
        self,
        images: torch.Tensor,
        fixed_probs: torch.Tensor | None = None,
        *,
        amp: bool = False,
        return_details: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward a single patient image bag ``(N, 3, 224, 224)`` through chunked Swin-T + MIL."""
        if images.ndim != 4 or images.shape[0] < 1:
            raise ValueError(f"Expected non-empty 4D image bag (N, C, H, W), got {tuple(images.shape)}")

        use_amp = bool(amp and images.device.type == "cuda")
        embeddings_chunks: list[torch.Tensor] = []
        prob_chunks: list[torch.Tensor] = []

        for start in range(0, images.shape[0], self.max_frames_per_forward):
            chunk = images[start : start + self.max_frames_per_forward]
            with torch.amp.autocast(device_type=images.device.type, enabled=use_amp):
                logits_img, feat = self.encoder.forward_features(chunk)
            embeddings_chunks.append(feat)
            if fixed_probs is None:
                prob_chunks.append(torch.softmax(logits_img.detach(), dim=1)[:, 1])

        embeddings = torch.cat(embeddings_chunks, dim=0)
        if fixed_probs is None:
            probs = torch.cat(prob_chunks, dim=0).detach()
        else:
            probs = torch.as_tensor(fixed_probs, dtype=embeddings.dtype, device=embeddings.device).detach()
            if probs.ndim != 1 or probs.shape[0] != images.shape[0]:
                raise ValueError("fixed_probs must have shape (N,) aligned with images.")

        with torch.amp.autocast(device_type=images.device.type, enabled=use_amp):
            bag_inputs = torch.cat([embeddings, probs[:, None].to(embeddings.dtype)], dim=1)
            logits, weights = self.aggregator(bag_inputs)

        if return_details:
            return logits, weights, embeddings, probs
        return logits, weights
