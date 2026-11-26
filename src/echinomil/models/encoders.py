"""Stage-1 image encoder wrappers (Swin-T primary, EfficientNet-B2 ablation)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = ("swin_t", "efficientnet_b2")

_BACKBONE_SPECS: dict[str, dict[str, Any]] = {
    "swin_t": {"embed_dim": 768, "default_input_size": 224, "default_dropout": 0.35},
    "efficientnet_b2": {"embed_dim": 1408, "default_input_size": 384, "default_dropout": 0.30},
}


class EchinoEncoder(nn.Module):
    """Unified Stage-1 ultrasound image encoder returning logits, embeddings, and spatial tokens.

    Wraps torchvision ``swin_t`` (768-d pooled embedding -> 769-d bag instance vector)
    or ``efficientnet_b2`` (1408-d pooled embedding -> 1409-d bag instance vector)
    while preserving exact torchvision parameter keys for strict checkpoint parity.
    """

    def __init__(
        self,
        backbone_name: str = "swin_t",
        *,
        num_classes: int = 2,
        dropout: float | None = None,
        pretrained: bool = True,
    ):
        super().__init__()
        name = str(backbone_name).strip().lower()
        if name not in _BACKBONE_SPECS:
            raise ValueError(
                f"Unsupported backbone {backbone_name!r}. Supported: {SUPPORTED_BACKBONES}"
            )
        spec = _BACKBONE_SPECS[name]
        eff_dropout = float(spec["default_dropout"] if dropout is None else dropout)
        weights = "IMAGENET1K_V1" if pretrained else None

        self.backbone_name = name
        self.num_classes = int(num_classes)
        self.dropout = eff_dropout
        self.embed_dim = int(spec["embed_dim"])
        self.feature_dim = self.embed_dim + 1
        self.input_size = int(spec["default_input_size"])

        if name == "swin_t":
            base = models.swin_t(weights=weights)
            in_features = base.head.in_features
            base.head = nn.Sequential(nn.Dropout(eff_dropout), nn.Linear(in_features, self.num_classes))
            self.backbone = base
        elif name == "efficientnet_b2":
            base = models.efficientnet_b2(weights=weights)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Sequential(
                nn.Dropout(eff_dropout), nn.Linear(in_features, self.num_classes)
            )
            self.backbone = base

    def extract_spatial_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-pooling NCHW spatial feature map (7x7 post-LayerNorm tokens for Swin-T)."""
        if self.backbone_name == "swin_t":
            tokens = self.backbone.features(x)
            tokens = self.backbone.norm(tokens)
            return self.backbone.permute(tokens)  # (B, 768, 7, 7)
        return self.backbone.features(x)  # (B, 1408, H', W')

    def forward_from_spatial_tokens(self, spatial_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Pool spatial tokens into embeddings, image logits, CE probability, and bag features.

        Preserves exact differentiability through BOTH the pooled embedding branch and the
        uncalibrated image-level CE probability branch for end-to-end Grad-CAM.
        """
        if self.backbone_name == "swin_t":
            embedding = self.backbone.flatten(self.backbone.avgpool(spatial_tokens))
            logits = self.backbone.head(embedding)
        else:
            embedding = torch.flatten(self.backbone.avgpool(spatial_tokens), 1)
            logits = self.backbone.classifier(embedding)

        ce_prob_col = torch.softmax(logits, dim=1)[:, 1:2]
        bag_features = torch.cat([embedding, ce_prob_col], dim=1)
        return {
            "spatial_tokens": spatial_tokens,
            "embedding": embedding,
            "logits": logits,
            "ce_prob": ce_prob_col.squeeze(1),
            "bag_features": bag_features,
        }

    def forward_with_spatial_tokens(
        self,
        x: torch.Tensor,
        *,
        detach_tokens: bool = False,
        requires_grad: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run encoder exposing post-LayerNorm spatial tokens alongside bag features.

        Args:
            x: Input image tensor ``(N, 3, H, W)``.
            detach_tokens: When True, computes spatial tokens under ``torch.no_grad()`` and
                detaches them into a leaf tensor (matching end-to-end Grad-CAM).
            requires_grad: When True, ensures ``spatial_tokens.requires_grad`` is enabled
                (and calls ``retain_grad()`` if non-leaf).
        """
        if detach_tokens:
            with torch.no_grad():
                tokens = self.extract_spatial_tokens(x)
            tokens = tokens.detach().requires_grad_(requires_grad)
        else:
            tokens = self.extract_spatial_tokens(x)
            if requires_grad:
                if not tokens.requires_grad:
                    tokens.requires_grad_(True)
                elif not tokens.is_leaf:
                    tokens.retain_grad()
        return self.forward_from_spatial_tokens(tokens)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, embedding)`` where logits is ``(B, 2)`` and embedding is ``(B, D)``."""
        out = self.forward_from_spatial_tokens(self.extract_spatial_tokens(x))
        return out["logits"], out["embedding"]

    def extract_instance_outputs(
        self,
        x: torch.Tensor,
        *,
        include_image_prob: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return logits, pooled embedding, image CE probability, and Stage-2 bag features."""
        out = self.forward_from_spatial_tokens(self.extract_spatial_tokens(x))
        bag_features = out["bag_features"] if include_image_prob else out["embedding"]
        return {
            "logits": out["logits"],
            "embedding": out["embedding"],
            "ce_prob": out["ce_prob"],
            "bag_features": bag_features,
        }

    def extract_769_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return concatenated ``[embedding, softmax(logits)[:, 1:2]]`` of shape ``(B, D+1)``."""
        return self.extract_instance_outputs(x, include_image_prob=True)["bag_features"]

    extract_bag_features = extract_769_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard image-level classification forward returning logits ``(B, 2)``."""
        logits, _ = self.forward_features(x)
        return logits

    def set_backbone_requires_grad(self, requires_grad: bool) -> None:
        """Freeze or unfreeze backbone parameters while leaving the classification head trainable."""
        if self.backbone_name == "swin_t":
            modules = (self.backbone.features, self.backbone.norm)
        else:
            modules = (self.backbone.features,)
        for module in modules:
            for param in module.parameters():
                param.requires_grad = bool(requires_grad)

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Return ``(backbone_params, head_params)`` for differential learning-rate optimization."""
        if self.backbone_name == "swin_t":
            backbone_params = list(self.backbone.features.parameters()) + list(
                self.backbone.norm.parameters()
            )
            head_params = list(self.backbone.head.parameters())
        else:
            backbone_params = list(self.backbone.features.parameters())
            head_params = list(self.backbone.classifier.parameters())
        return backbone_params, head_params


class SwinTEncoder(EchinoEncoder):
    """Primary Swin-T Stage-1 encoder (224x224 input, 768-d embedding, 769-d MIL feature)."""

    def __init__(self, *, num_classes: int = 2, dropout: float = 0.35, pretrained: bool = True):
        super().__init__(
            "swin_t",
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
        )


class EfficientNetB2Encoder(EchinoEncoder):
    """Ablation EfficientNet-B2 Stage-1 encoder (384x384 input, 1408-d embedding, 1409-d MIL feature)."""

    def __init__(self, *, num_classes: int = 2, dropout: float = 0.30, pretrained: bool = True):
        super().__init__(
            "efficientnet_b2",
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
        )


def build_encoder(
    backbone_name: str = "swin_t",
    *,
    num_classes: int = 2,
    dropout: float | None = None,
    pretrained: bool = True,
) -> EchinoEncoder:
    """Factory function constructing an EchinoEncoder for the requested backbone."""
    return EchinoEncoder(
        backbone_name=backbone_name,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
    )
