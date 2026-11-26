"""Pure-PyTorch Set Transformer MIL aggregator (ISAB + PMA ablation)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiheadAttentionBlock(nn.Module):
    """Multihead attention block with pre-residual LayerNorm and GELU feed-forward network."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(q, kv, kv)
        q = self.norm1(q + out)
        q = self.norm2(q + self.ffn(q))
        return q


class ISAB(nn.Module):
    """Induced Set Attention Block (Lee et al., ICML 2019)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_inducing: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.inducing_points = nn.Parameter(torch.randn(1, n_inducing, d_model) * 0.02)
        self.mab1 = MultiheadAttentionBlock(d_model, n_heads, dropout)
        self.mab2 = MultiheadAttentionBlock(d_model, n_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        inducing = self.inducing_points.expand(batch_size, -1, -1)
        hidden = self.mab1(inducing, x)
        return self.mab2(x, hidden)


class PMA(nn.Module):
    """Pooling by Multihead Attention into ``n_seeds`` summary vectors."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_seeds: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(1, n_seeds, d_model) * 0.02)
        self.mab = MultiheadAttentionBlock(d_model, n_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        seeds = self.seeds.expand(batch_size, -1, -1)
        return self.mab(seeds, x)


class SetTransformerMIL(nn.Module):
    """Permutation-invariant Set Transformer MIL aggregator (1 ISAB + PMA).

    Default hyperparameters match the manuscript supplementary ablation:
    ``hidden_dim=256``, ``n_heads=4``, ``n_inducing=8``, ``n_isab=1``, ``n_seeds=1``.
    """

    def __init__(
        self,
        input_dim: int = 769,
        hidden_dim: int = 256,
        n_heads: int = 4,
        n_inducing: int = 8,
        n_isab: int = 1,
        n_seeds: int = 1,
        dropout: float = 0.25,
        num_classes: int = 2,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        self.n_inducing = int(n_inducing)
        self.n_isab = int(n_isab)
        self.n_seeds = int(n_seeds)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)

        self.instance = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.isab_layers = nn.ModuleList([
            ISAB(self.hidden_dim, self.n_heads, self.n_inducing, self.dropout)
            for _ in range(self.n_isab)
        ])
        self.pma = PMA(self.hidden_dim, self.n_heads, n_seeds=self.n_seeds, dropout=self.dropout)
        self.classifier = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(
        self,
        bag: torch.Tensor,
        return_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Aggregate a single patient bag ``(N, D)`` into class logits ``(2,)``.

        Args:
            bag: Per-frame feature tensor of shape ``(N, input_dim)`` (or ``(1, N, input_dim)``).
            return_attention: When True (default), returns ``(logits, weights)`` where
                ``weights`` are softmax-normalized cosine-similarity importance weights ``(N,)``.
                When False, returns ``logits`` alone.
        """
        if bag.ndim == 3 and bag.shape[0] == 1:
            bag = bag.squeeze(0)
        if bag.ndim != 2 or bag.shape[0] < 1:
            raise ValueError(f"Expected non-empty 2D bag tensor (N, D), got {tuple(bag.shape)}")

        h = self.instance(bag).unsqueeze(0)  # (1, N, hidden_dim)
        for isab in self.isab_layers:
            h = isab(h)

        pooled = self.pma(h).mean(dim=1)  # (1, hidden_dim)
        logits = self.classifier(pooled).squeeze(0)  # (2,)
        if not return_attention:
            return logits

        h_flat = h.squeeze(0)
        p = pooled.squeeze(0)
        sim = F.cosine_similarity(h_flat, p.unsqueeze(0), dim=1)
        weights = torch.softmax(sim, dim=0)
        return logits, weights


SetTransformerAggregator = SetTransformerMIL
