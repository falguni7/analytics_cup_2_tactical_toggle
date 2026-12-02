"""Stage 1 forecaster (PLAN.md section 3).

Given all 23 nodes at a window's first frame, and afterwards only the 11
opponents and the ball, roll our 11 players forward frame by frame:

  for t = 0 .. H-1:
      nodes at t: our players at their current position (real at t = 0, the
                  model's own prediction after that), opponents and ball real
      -> embedding -> [spatial block -> temporal block (causal, cached)] x L
      -> our players' velocity -> position at t + 1

Our position at t + 1 depends only on frames <= t. Node features per frame:
x / 52.5, y / 34, velocity / 10 (m/s; 0 at the first frame), velocity-known
flag, keeper flag, observed flag (1 = real input, 0 = own prediction),
detected flag (always 0 for our own predictions), ball height / 10. Plus learned embeddings of team (ours /
theirs / ball) and of the frame number.
"""

from __future__ import annotations

import torch
from torch import nn

from tactical_toggle.data.dataset import N_NODES, OURS
from tactical_toggle.model.layers import SpatialBlock, TemporalBlock

SCALE = torch.tensor([52.5, 34.0])
N_FEATURES = 9


class Forecaster(nn.Module):
    def __init__(self, d: int = 128, blocks: int = 4, heads: int = 4, dropout: float = 0.1,
                 max_len: int = 64, dt: float = 0.2, v_scale: float = 5.0):
        super().__init__()
        self.dt, self.v_scale, self.max_len = dt, v_scale, max_len
        self.config = dict(d=d, blocks=blocks, heads=heads, dropout=dropout, max_len=max_len,
                           dt=dt, v_scale=v_scale)
        self.inp = nn.Linear(N_FEATURES, d)
        self.team_emb = nn.Embedding(3, d)
        self.time_emb = nn.Embedding(max_len, d)
        self.spatial = nn.ModuleList(SpatialBlock(d, heads, dropout) for _ in range(blocks))
        self.temporal = nn.ModuleList(TemporalBlock(d, heads, dropout, max_len) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)   # start as "stand still"

    def forward(self, batch: dict, horizon: int | None = None) -> torch.Tensor:
        """Roll out our 11 players. Returns positions [B, H, 11, 2] in metres for
        frames 0 .. H-1 (frame 0 is the real start)."""
        pos, det = batch["pos"], batch["detected"]
        B, T, N, _ = pos.shape
        H = T if horizon is None else min(horizon, T)
        scale = SCALE.to(pos.device)
        team_e = self.team_emb(batch["team"])                       # [B, N, D]
        is_gk = batch["is_gk"].float()
        ball_z = batch["ball_z"]

        caches = [{} for _ in self.temporal]
        ours = pos[:, 0, OURS]
        out, prev_nodes = [ours], None
        for t in range(H - 1):
            nodes = pos[:, t].clone()
            nodes[:, OURS] = ours
            if prev_nodes is None:
                vel = torch.zeros_like(nodes)
                known = torch.zeros(B, N, device=pos.device)
            else:
                vel = (nodes - prev_nodes) / self.dt
                known = torch.ones(B, N, device=pos.device)
            observed = torch.ones(B, N, device=pos.device)
            detected = det[:, t].float()
            if t > 0:
                observed[:, OURS] = 0.0
                # Our players after frame 0 are the model's own predictions: their real
                # detected flag would leak where the real player is (inside or outside the
                # camera view), so it is zeroed.
                detected[:, OURS] = 0.0
            zcol = torch.zeros(B, N, device=pos.device)
            zcol[:, -1] = ball_z[:, t] / 10
            f = torch.stack([nodes[..., 0] / scale[0], nodes[..., 1] / scale[1],
                             vel[..., 0] / 10, vel[..., 1] / 10, known, is_gk, observed,
                             detected, zcol], dim=-1)
            h = self.inp(f) + team_e + self.time_emb.weight[t]
            npos = nodes / scale
            for sp, tm, cache in zip(self.spatial, self.temporal, caches):
                h = sp(h, npos)
                h = tm.step(h.reshape(B * N, -1), cache).view(B, N, -1)
            v = self.head(h[:, OURS]) * self.v_scale                   # m/s
            prev_nodes = nodes
            ours = ours + v * self.dt
            out.append(ours)
        return torch.stack(out, dim=1)


def stage1_loss(pred: torch.Tensor, batch: dict, dt: float = 0.2, v_max: float = 9.5,
                w_vel: float = 1.0, w_acc: float = 0.1, w_speed: float = 0.5,
                w_estimated: float = 0.5) -> tuple[torch.Tensor, dict]:
    """Trajectory loss of the past Analytics Cup entry "Off Ball Run Decision Making
    and Route Optimization" (repo skill_corner_analytics_cup_tracking_data_research),
    with consistent units, on our 11 players, frames 1 .. H-1.

    pred [B, H, 11, 2]. Weight per target: 1 if camera-detected, w_estimated if
    estimated, 0 on padding. Velocity / acceleration terms use the smallest
    weight of the frames involved. Frame 0 (the real start) is not scored."""
    H = pred.shape[1]
    real = batch["pos"][:, :H, OURS]
    m = batch["frame_mask"][:, :H, None].float()
    w = m * torch.where(batch["detected"][:, :H, OURS], 1.0, w_estimated)   # [B, H, 11]

    def wmean(x, wt):
        return (x * wt).sum() / wt.sum().clamp_min(1.0)

    l_pos = wmean(((pred - real) ** 2).sum(-1)[:, 1:], w[:, 1:])
    pv, rv = pred.diff(dim=1) / dt, real.diff(dim=1) / dt
    wv = torch.minimum(w[:, 1:], w[:, :-1])
    l_vel = wmean(((pv - rv) ** 2).sum(-1), wv)
    pa, ra = pv.diff(dim=1) / dt, rv.diff(dim=1) / dt
    wa = torch.minimum(wv[:, 1:], wv[:, :-1])
    l_acc = wmean(((pa - ra) ** 2).sum(-1), wa) if H > 2 else pred.new_zeros(())
    l_speed = wmean(torch.relu(pv.norm(dim=-1) - v_max) ** 2, (wv > 0).float())
    loss = l_pos + w_vel * l_vel + w_acc * l_acc + w_speed * l_speed
    return loss, {"pos": l_pos.item(), "vel": l_vel.item(), "acc": l_acc.item(), "speed": l_speed.item()}
