"""Stage 2 start model: conditional flow matching over our 11 at a spell start (PLAN.md section 3).

A small generative model of whole-team shapes. Flow matching: for a real
shape x1 (our 11, normalised) and noise x0 ~ N(0, I), the point at time t is
x_t = (1 - t) x0 + t x1, and the network learns the velocity x1 - x0 at
(x_t, t, situation). Sampling follows the learned velocity from fresh noise
with `steps` Euler steps; each noise gives a different shape.

Network (permutation-equivariant in our outfield players):
  situation  11 opponents + ball as nodes -> `ctx_blocks` self-attention blocks
  our team   our 11 noisy positions + keeper flag; no index or slot
             embedding, so the 10 outfield nodes are interchangeable and the
             arbitrary order of the targets cannot matter (no Hungarian
             matching needed). The keeper is told apart by its flag.
             `blocks` x [self-attention among our 11 (the joint shape),
             cross-attention to the situation, feed-forward]
  conditioning  [style | context | system] + start type + loss location +
             the flow time t -> MLP -> added to our nodes before every block
  output     velocity per node (2)
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_OPP_FEAT = 7
N_BALL_FEAT = 7


def time_embedding(t: torch.Tensor, dim: int = 16) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000.0 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float, ffn: int, cross: bool):
        super().__init__()
        self.n1, self.att = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross = cross
        if cross:
            self.n2, self.catt = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, ctx=None):
        x = self.n1(h)
        h = h + self.drop(self.att(x, x, x, need_weights=False)[0])
        if self.cross:
            h = h + self.drop(self.catt(self.n2(h), ctx, ctx, need_weights=False)[0])
        return h + self.drop(self.ff(self.n3(h)))


class StartFlow(nn.Module):
    def __init__(self, cond_dim: int, extra_dim: int, d: int = 64, blocks: int = 2, ctx_blocks: int = 1,
                 heads: int = 4, ffn: int = 2, dropout: float = 0.1, t_dim: int = 16):
        super().__init__()
        self.config = dict(cond_dim=cond_dim, extra_dim=extra_dim, d=d, blocks=blocks, ctx_blocks=ctx_blocks,
                           heads=heads, ffn=ffn, dropout=dropout, t_dim=t_dim)
        self.t_dim = t_dim
        self.opp_in, self.ball_in = nn.Linear(N_OPP_FEAT, d), nn.Linear(N_BALL_FEAT, d)
        self.kind = nn.Embedding(2, d)                                  # opponent / ball
        self.ctx = nn.ModuleList(Block(d, heads, dropout, ffn, cross=False) for _ in range(ctx_blocks))
        self.our_in = nn.Linear(3, d)                                   # x, y, keeper flag
        self.cond = nn.Sequential(nn.Linear(cond_dim + extra_dim + t_dim, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads, dropout, ffn, cross=True) for _ in range(blocks))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def situation(self, opp: torch.Tensor, ball: torch.Tensor) -> torch.Tensor:
        """[B, 12, d] situation features (independent of t: computed once per sample)."""
        h = torch.cat([self.opp_in(opp) + self.kind.weight[0], (self.ball_in(ball) + self.kind.weight[1])[:, None]], 1)
        for b in self.ctx:
            h = b(h)
        return h

    def forward(self, x_t, t, ctx, cond, extra):
        """x_t [B, 11, 2] noisy shape (keeper first), t [B], ctx [B, 12, d] -> velocity [B, 11, 2]."""
        gk = torch.zeros_like(x_t[..., :1])
        gk[:, 0] = 1.0
        c = self.cond(torch.cat([cond, extra, time_embedding(t, self.t_dim)], -1))[:, None]
        h = self.our_in(torch.cat([x_t, gk], -1))
        for b in self.blocks:
            h = b(h + c, ctx)
        return self.out(h)

    def loss(self, batch: dict, gen: torch.Generator | None = None, weight_estimated: float = 0.5):
        """Flow-matching loss; estimated (not detected) target positions count `weight_estimated`."""
        x1 = batch["target"]
        B, dev = x1.shape[0], x1.device
        x0 = torch.randn(x1.shape, generator=gen, device="cpu").to(dev)
        t = torch.rand(B, generator=gen, device="cpu").to(dev)
        x_t = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        v = self(x_t, t, self.situation(batch["opp"], batch["ball"]), batch["cond"], batch["extra"])
        w = torch.where(batch["target_det"], 1.0, weight_estimated)
        return ((v - (x1 - x0)) ** 2).sum(-1).mul(w).sum() / w.sum()

    @torch.no_grad()
    def sample(self, batch: dict, n: int, steps: int = 20, gen: torch.Generator | None = None) -> torch.Tensor:
        """n shapes per row: [B, n, 11, 2], normalised as the target."""
        B, dev = batch["opp"].shape[0], batch["opp"].device
        rep = lambda x: x.repeat_interleave(n, 0)
        ctx = rep(self.situation(batch["opp"], batch["ball"]))
        cond, extra = rep(batch["cond"]), rep(batch["extra"])
        x = torch.randn((B * n, 11, 2), generator=gen, device="cpu").to(dev)
        for k in range(steps):
            t = torch.full((B * n,), k / steps, device=dev)
            x = x + self(x, t, ctx, cond, extra) / steps
        return x.view(B, n, 11, 2)
