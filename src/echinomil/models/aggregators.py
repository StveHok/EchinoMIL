"""Stage-2 patient-level MIL aggregators and unified aggregator factory."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from echinomil.models.mamba import MambaStyleMIL
from echinomil.models.set_transformer import SetTransformerMIL


_AGGREGATOR_ALIASES = {
    "gated_attention": "gated_attention",
    "vanilla_attention": "gated_attention",
    "attention": "gated_attention",
    "feature_mean": "feature_mean",
    "embedding_mean": "feature_mean",
    "mean_pooling": "feature_mean",
    "probability_mean": "probability_mean",
    "prob_mean": "probability_mean",
    "set_transformer": "set_transformer",
    "mamba_style": "mamba_style",
    "mamba_mil": "mamba_style",
}


def canonical_aggregator_name(method: str) -> str:
    """Resolve canonical aggregator identifier from modern or legacy method aliases."""
    key = str(method).strip().lower()
    if key not in _AGGREGATOR_ALIASES:
        supported = sorted(set(_AGGREGATOR_ALIASES.values()))
        raise ValueError(f"Unsupported aggregator method {method!r}. Supported: {supported}")
    return _AGGREGATOR_ALIASES[key]


class GatedAttentionMIL(nn.Module):
    """Two-branch gated attention MIL aggregator (Ilse et al., ICML 2018).

    Architecture and parameter names match the manuscript reference checkpoints exactly:
    ``instance -> attn_v (tanh) * attn_u (sigmoid) -> attn_w -> softmax -> classifier``.
    """

    def __init__(
        self,
        input_dim: int = 769,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.25,
        num_classes: int = 2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.attn_dim = int(attn_dim)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)

        self.instance = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.attn_v = nn.Sequential(nn.Linear(self.hidden_dim, self.attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(self.hidden_dim, self.attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(self.attn_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Aggregate a patient feature bag ``(N, D)`` into logits ``(2,)`` and weights ``(N,)``."""
        if bag.ndim == 3 and bag.shape[0] == 1:
            bag = bag.squeeze(0)
        if bag.ndim != 2 or bag.shape[0] < 1:
            raise ValueError(f"Expected non-empty 2D bag tensor (N, D), got {tuple(bag.shape)}")

        h = self.instance(bag)
        a = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(1)
        weights = torch.softmax(a, dim=0)
        pooled = torch.sum(weights.unsqueeze(1) * h, dim=0)
        logits = self.classifier(pooled)
        if not return_attention:
            return logits
        return logits, weights


class FeatureMeanMIL(nn.Module):
    """Uniform feature-space mean pooling MIL aggregator ablation."""

    def __init__(
        self,
        input_dim: int = 769,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        num_classes: int = 2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)

        self.instance = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if bag.ndim == 3 and bag.shape[0] == 1:
            bag = bag.squeeze(0)
        if bag.ndim != 2 or bag.shape[0] < 1:
            raise ValueError(f"Expected non-empty 2D bag tensor (N, D), got {tuple(bag.shape)}")

        pooled = self.instance(bag).mean(dim=0)
        logits = self.classifier(pooled)
        if not return_attention:
            return logits
        weights = torch.full(
            (bag.shape[0],),
            1.0 / float(bag.shape[0]),
            dtype=bag.dtype,
            device=bag.device,
        )
        return logits, weights


class ProbabilityMeanAggregator(nn.Module):
    """Untrained baseline averaging the frame-level CE probability (last column of bag)."""

    def __init__(self, input_dim: int = 769, eps: float = 1e-7):
        super().__init__()
        self.input_dim = int(input_dim)
        self.eps = float(eps)

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if bag.ndim == 3 and bag.shape[0] == 1:
            bag = bag.squeeze(0)
        if bag.ndim != 2 or bag.shape[0] < 1:
            raise ValueError(f"Expected non-empty 2D bag tensor (N, D), got {tuple(bag.shape)}")

        mean_prob = torch.clamp(bag[:, -1].mean(), min=self.eps, max=1.0 - self.eps)
        logits = torch.stack([torch.log(1.0 - mean_prob), torch.log(mean_prob)], dim=0)
        if not return_attention:
            return logits
        weights = torch.full(
            (bag.shape[0],),
            1.0 / float(bag.shape[0]),
            dtype=bag.dtype,
            device=bag.device,
        )
        return logits, weights


def build_aggregator(
    method: str = "gated_attention",
    input_dim: int = 769,
    **kwargs: Any,
) -> nn.Module:
    """Build a Stage-2 patient-level MIL aggregator by canonical name or alias.

    Supported methods:
        - ``"gated_attention"`` (legacy alias: ``"vanilla_attention"``)
        - ``"feature_mean"`` (legacy alias: ``"embedding_mean"``)
        - ``"probability_mean"`` (alias: ``"prob_mean"``)
        - ``"set_transformer"``
        - ``"mamba_style"`` (alias: ``"mamba_mil"``)
    """
    canonical = canonical_aggregator_name(method)
    if canonical == "gated_attention":
        return GatedAttentionMIL(
            input_dim=input_dim,
            hidden_dim=int(kwargs.get("hidden_dim", 256)),
            attn_dim=int(kwargs.get("attn_dim", 128)),
            dropout=float(kwargs.get("dropout", 0.25)),
            num_classes=int(kwargs.get("num_classes", 2)),
        )
    if canonical == "feature_mean":
        return FeatureMeanMIL(
            input_dim=input_dim,
            hidden_dim=int(kwargs.get("hidden_dim", 256)),
            dropout=float(kwargs.get("dropout", 0.25)),
            num_classes=int(kwargs.get("num_classes", 2)),
        )
    if canonical == "probability_mean":
        return ProbabilityMeanAggregator(
            input_dim=input_dim,
            eps=float(kwargs.get("eps", 1e-7)),
        )
    if canonical == "set_transformer":
        return SetTransformerMIL(
            input_dim=input_dim,
            hidden_dim=int(kwargs.get("hidden_dim", 256)),
            n_heads=int(kwargs.get("n_heads", 4)),
            n_inducing=int(kwargs.get("n_inducing", 8)),
            n_isab=int(kwargs.get("n_isab", 1)),
            n_seeds=int(kwargs.get("n_seeds", 1)),
            dropout=float(kwargs.get("dropout", 0.25)),
            num_classes=int(kwargs.get("num_classes", 2)),
        )
    if canonical == "mamba_style":
        return MambaStyleMIL(
            input_dim=input_dim,
            hidden_dim=int(kwargs.get("hidden_dim", kwargs.get("d_model", 256))),
            d_state=int(kwargs.get("d_state", 16)),
            d_conv=int(kwargs.get("d_conv", 4)),
            expand=int(kwargs.get("expand", 2)),
            n_layers=int(kwargs.get("n_layers", 1)),
            attn_dim=int(kwargs.get("attn_dim", 128)),
            dropout=float(kwargs.get("dropout", 0.25)),
            num_classes=int(kwargs.get("num_classes", 2)),
            order_by_prob=bool(kwargs.get("order_by_prob", True)),
        )
    raise ValueError(f"Unhandled canonical aggregator method: {canonical}")


AttentionAggregator = GatedAttentionMIL
MeanPoolingAggregator = FeatureMeanMIL
