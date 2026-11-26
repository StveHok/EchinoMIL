"""Pure-PyTorch Mamba-style causal selective state-space MIL aggregator ablation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def order_bag_by_image_prob(bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sort bag rows ascending by image-level CE probability (last feature column)."""
    if bag.shape[0] <= 1:
        idx = torch.arange(bag.shape[0], device=bag.device, dtype=torch.long)
        return bag, idx
    idx = torch.argsort(bag[:, -1], dim=0, stable=True)
    return bag.index_select(0, idx), idx


class SelectiveSSM(nn.Module):
    """Pure-PyTorch causal selective state-space model block (S6 scan).

    Default manuscript configuration: ``d_model=256``, ``d_state=16``,
    ``d_conv=4``, ``expand=2``.
    """

    def __init__(
        self,
        d_model: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.d_model * self.expand

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            padding=self.d_conv - 1,
            groups=self.d_inner,
            bias=True,
        )

        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.xavier_uniform_(self.x_proj.weight)
        with torch.no_grad():
            self.dt_proj.bias.fill_(0.5)

    def _selective_scan(
        self,
        x: torch.Tensor,
        delta: torch.Tensor,
        a_mat: torch.Tensor,
        b_mat: torch.Tensor,
        c_mat: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, d_inner = x.shape
        d_state = a_mat.shape[1]
        h = torch.zeros(batch_size, d_inner, d_state, device=x.device, dtype=x.dtype)
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            delta_t = delta[:, t, :].unsqueeze(-1)  # (B, d_inner, 1)
            a_bar = torch.exp(delta_t * a_mat.unsqueeze(0))
            b_bar = delta_t * b_mat[:, t, :].unsqueeze(1)
            x_t = x[:, t, :].unsqueeze(-1)
            h = a_bar * h + b_bar * x_t
            y_t = (h * c_mat[:, t, :].unsqueeze(1)).sum(dim=-1)
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(0)
        _, seq_len, _ = x.shape

        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        x_conv = self.conv1d(x_branch.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        x_conv = F.silu(x_conv)

        x_ssm = self.x_proj(x_conv)
        b_input = x_ssm[:, :, : self.d_state]
        c_input = x_ssm[:, :, self.d_state : 2 * self.d_state]
        delta_raw = x_ssm[:, :, -1:]

        delta = F.softplus(self.dt_proj(delta_raw))
        a_mat = -torch.exp(self.A_log)
        y = self._selective_scan(x_conv, delta, a_mat, b_input, c_input)
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x_conv
        y = y * F.silu(z)
        out = self.out_proj(y)
        return out.squeeze(0) if single else out


class MambaStyleMIL(nn.Module):
    """Causal selective state-space MIL aggregator ordered by image-level CE probability.

    Architecture:
        ``bag (N, D) -> optional sort by image CE prob -> Linear(D->256)+ReLU+Dropout
        -> SelectiveSSM residual block(s) -> gated attention pooling -> Linear(256->2)``.
    """

    def __init__(
        self,
        input_dim: int = 769,
        hidden_dim: int = 256,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        n_layers: int = 1,
        attn_dim: int = 128,
        dropout: float = 0.25,
        num_classes: int = 2,
        order_by_prob: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.n_layers = int(n_layers)
        self.attn_dim = int(attn_dim)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)
        self.order_by_prob = bool(order_by_prob)

        self.instance = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.mamba_layers = nn.ModuleList([
            SelectiveSSM(
                d_model=self.hidden_dim,
                d_state=self.d_state,
                d_conv=self.d_conv,
                expand=self.expand,
            )
            for _ in range(self.n_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.hidden_dim) for _ in range(self.n_layers)
        ])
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
        *,
        order_by_prob: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """Aggregate a single patient bag ``(N, D)`` into class logits ``(2,)``.

        When ``order_by_prob`` is active (default True), frames are sorted ascending by
        the last feature dimension (image-level CE probability) prior to the causal scan,
        and returned attention weights are mapped back to the caller's original frame order.
        """
        if bag.ndim == 3 and bag.shape[0] == 1:
            bag = bag.squeeze(0)
        if bag.ndim != 2 or bag.shape[0] < 1:
            raise ValueError(f"Expected non-empty 2D bag tensor (N, D), got {tuple(bag.shape)}")

        use_ordering = self.order_by_prob if order_by_prob is None else bool(order_by_prob)
        sort_idx: torch.Tensor | None = None
        if use_ordering and bag.shape[0] > 1:
            bag, sort_idx = order_bag_by_image_prob(bag)

        h = self.instance(bag).unsqueeze(0)
        for norm, mamba in zip(self.layer_norms, self.mamba_layers):
            h = h + mamba(norm(h))
        h = h.squeeze(0)

        scores = self.attn_w(self.attn_v(h) * self.attn_u(h)).squeeze(1)
        weights_sorted = torch.softmax(scores, dim=0)
        pooled = torch.sum(weights_sorted.unsqueeze(1) * h, dim=0)
        logits = self.classifier(pooled)
        if not return_attention:
            return logits

        if sort_idx is not None:
            weights = torch.empty_like(weights_sorted)
            weights.scatter_(0, sort_idx, weights_sorted)
        else:
            weights = weights_sorted
        return logits, weights


MambaMILAggregator = MambaStyleMIL
