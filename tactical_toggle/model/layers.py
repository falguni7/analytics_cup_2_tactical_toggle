"""Building blocks of the spatio-temporal GNN.

  SpatialBlock   attention over the 23 nodes of one frame (a GNN on the complete
                 graph). The relative geometry of every pair (dx, dy, distance)
                 goes through a small MLP and is added as an attention bias.
  TemporalBlock  causal attention of each node over its own earlier frames, with
                 a learned bias per head and time lag. It runs one frame at a time
                 and keeps the keys and values of earlier frames in a cache, so a
                 full rollout costs about as much as one pass over the window.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class GeometryBias(nn.Module):
    """Pairwise (dx, dy, distance) -> one attention bias per head."""

    def __init__(self, heads: int, hidden: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, heads))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """pos [M, N, 2] (normalised units) -> bias [M, heads, N, N]."""
        d = pos[:, None, :, :] - pos[:, :, None, :]          # [M, N(query), N(key), 2]
        dist = d.norm(dim=-1, keepdim=True)
        return self.mlp(torch.cat([d, dist], dim=-1)).permute(0, 3, 1, 2)


def _ff(d: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))


class SpatialBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.h, self.dh, self.p = heads, d // heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.geo = GeometryBias(heads)
        self.ff, self.drop = _ff(d, dropout), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """x [M, N, D], pos [M, N, 2] -> [M, N, D]."""
        M, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(M, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.geo(pos),
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(M, N, D)))
        return x + self.drop(self.ff(self.norm2(x)))


class TemporalBlock(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float = 0.1, max_len: int = 64):
        super().__init__()
        self.h, self.dh, self.p = heads, d // heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.lag_bias = nn.Parameter(torch.zeros(heads, max_len))
        self.ff, self.drop = _ff(d, dropout), nn.Dropout(dropout)

    def step(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        """One new frame. x [M, D] (M = batch x nodes); cache holds 'k', 'v' of
        earlier frames [M, heads, t, dh] and is updated in place."""
        M, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(M, 3, self.h, 1, self.dh).unbind(1)
        if "k" in cache:
            k, v = torch.cat([cache["k"], k], dim=2), torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
        t = k.shape[2]
        lags = torch.arange(t - 1, -1, -1, device=x.device)    # lag of each key frame
        bias = self.lag_bias[:, lags][None, :, None, :]          # [1, heads, 1, t]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(M, -1, -1, -1),
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.reshape(M, D)))
        return x + self.drop(self.ff(self.norm2(x)))
