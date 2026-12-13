"""Service history blocks retained from the local LTFP implementation."""

import torch
from torch import nn
from torch.nn import functional as F


class CausalConv1d(nn.Module):
    """A length-preserving convolution that only reads current or past steps."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        super().__init__()
        kernel_size = 3
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(values, (self.left_padding, 0)))


class _ResidualTemporalBlock(nn.Module):
    def __init__(self, hidden_dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = CausalConv1d(hidden_dim, hidden_dim, dilation)
        self.norm = nn.BatchNorm1d(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        update = self.dropout(F.relu(self.norm(self.conv(values))))
        return values + update


class _TemporalAttentionBranch(nn.Module):
    """LTFP-style TCN branch with latest-state and attention readout."""

    def __init__(
        self, input_dim: int, hidden_dim: int, layers: int, dropout: float
    ) -> None:
        super().__init__()
        self.project = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            _ResidualTemporalBlock(hidden_dim, 2**index, dropout)
            for index in range(layers)
        )
        self.attention = nn.Linear(hidden_dim, 1)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        values = self.project(sequence).transpose(1, 2)
        for block in self.blocks:
            values = block(values)
        values = values.transpose(1, 2)
        weights = torch.softmax(self.attention(values).squeeze(-1), dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
        return self.readout(torch.cat((values[:, -1], pooled), dim=-1))
