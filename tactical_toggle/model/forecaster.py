"""Stage 1 forecaster (PLAN.md section 3): two streams, information flows one way.

Given all 23 nodes at a window's first frame, and afterwards only the 11
opponents and the ball, roll our 11 players forward frame by frame.

  Opponent stream (the situation encoder)
      a graph over the 11 opponents + ball only, every frame, all frames at once:
      [spatial block (12 nodes) -> causal temporal block] x L.
      It never sees our team, so it describes the situation the same way whatever
      system we defend in. Frozen in stage 2, and its features are the space in
      which similar situations are matched for the pseudo-pairs.
  Our-team stream (the rollout)
      for t = 0 .. H-1:
          our 11 at their current position (real at t = 0, own prediction after)
          -> [spatial block: our 11 attend to each other and to the opponent
              stream's features of the same block and frame (read only)
              -> causal temporal block (cached)] x L
          -> our players' velocity -> position at t + 1

  Conditioning vector (optional, cond_dim > 0)
      one vector per window -> small MLP -> added to our players' embeddings at
      every frame of the rollout. In stage 1 it is the team's style (hand-made
      features from one other match, tactical_toggle/data/style_features.py,
      21 numbers) followed by the match context at the first frame (minute,
      game state, home; tactical_toggle/data/context.py, 7 numbers). The
      opponent stream never sees it; the model is not told the phase of play.

Our position at t + 1 depends only on frames <= t. Node features per frame:
x / 52.5, y / 34, velocity / 10 (m/s; 0 at the first frame), velocity-known
flag, keeper flag, observed flag (1 = real input, 0 = own prediction),
detected flag (always 0 for our own predictions), ball height / 10 (ball only).
Plus learned embeddings of team (ours / theirs / ball) and of the frame number.
"""

from __future__ import annotations

import torch
from torch import nn

from tactical_toggle.data.dataset import OURS
from tactical_toggle.model.layers import SpatialBlock, TemporalBlock

SCALE = torch.tensor([52.5, 34.0])
N_FEATURES = 9
SITUATION = slice(11, 23)      # opponents + ball in the dataset's node order


def node_features(nodes, prev, gk, observed, detected, ball_z, dt):
    """nodes / prev [..., N, 2] (prev None at the first frame); gk, observed,
    detected [..., N]; ball_z [...] or None (no ball among the nodes; else the
    ball is the last node) -> [..., N, 9]."""
    scale = SCALE.to(nodes.device)
    if prev is None:
        vel, known = torch.zeros_like(nodes), torch.zeros_like(gk)
    else:
        vel, known = (nodes - prev) / dt, torch.ones_like(gk)
    z = torch.zeros_like(gk)
    if ball_z is not None:
        z[..., -1] = ball_z / 10
    return torch.stack([nodes[..., 0] / scale[0], nodes[..., 1] / scale[1], vel[..., 0] / 10,
                        vel[..., 1] / 10, known, gk, observed, detected, z], dim=-1)


class Forecaster(nn.Module):
    def __init__(self, d: int = 128, blocks: int = 4, heads: int = 4, dropout: float = 0.1,
                 max_len: int = 64, dt: float = 0.2, v_scale: float = 5.0, cond_dim: int = 0,
                 style_dim: int | None = None):
        super().__init__()
        cond_dim = style_dim if style_dim is not None else cond_dim   # older checkpoints
        self.dt, self.v_scale, self.max_len, self.d = dt, v_scale, max_len, d
        self.config = dict(d=d, blocks=blocks, heads=heads, dropout=dropout, max_len=max_len,
                           dt=dt, v_scale=v_scale, cond_dim=cond_dim)
        self.team_emb = nn.Embedding(3, d)
        # opponent stream
        self.opp_inp = nn.Linear(N_FEATURES, d)
        self.opp_time = nn.Embedding(max_len, d)
        self.opp_spatial = nn.ModuleList(SpatialBlock(d, heads, dropout) for _ in range(blocks))
        self.opp_temporal = nn.ModuleList(TemporalBlock(d, heads, dropout, max_len) for _ in range(blocks))
        # our-team stream
        self.inp = nn.Linear(N_FEATURES, d)
        self.time_emb = nn.Embedding(max_len, d)
        self.spatial = nn.ModuleList(SpatialBlock(d, heads, dropout, context=True) for _ in range(blocks))
        self.temporal = nn.ModuleList(TemporalBlock(d, heads, dropout, max_len) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)   # start as "stand still"
        # conditioning vector (style + context) -> added to our players' embeddings
        self.cond_dim = cond_dim
        if cond_dim:
            self.style_in = nn.Sequential(nn.Linear(cond_dim, d), nn.GELU(), nn.Linear(d, d))

    def encode_situation(self, batch: dict, horizon: int | None = None) -> list[torch.Tensor]:
        """Opponent stream over frames 0 .. H-1. Returns the features after each
        block, [B, H, 12, D] each (opponents in dataset order, ball last).
        Causal: features at frame t use frames <= t only."""
        pos = batch["pos"][:, :, SITUATION]
        B, T, N, _ = pos.shape
        H = T if horizon is None else min(horizon, T)
        pos = pos[:, :H]
        prev = torch.cat([pos[:, :1], pos[:, :-1]], dim=1)
        gk = batch["is_gk"][:, SITUATION].float()[:, None].expand(B, H, N)
        f = node_features(pos, prev, gk, torch.ones_like(gk), batch["detected"][:, :H, SITUATION].float(),
                          batch["ball_z"][:, :H], self.dt)
        f[:, 0, :, 2:5] = 0.0                    # no velocity at the first frame
        h = (self.opp_inp(f) + self.team_emb(batch["team"][:, SITUATION])[:, None]
             + self.opp_time.weight[:H][None, :, None])
        npos = (pos / SCALE.to(pos.device)).reshape(B * H, N, 2)
        D = h.shape[-1]
        out = []
        for sp, tm in zip(self.opp_spatial, self.opp_temporal):
            h = sp(h.reshape(B * H, N, D), npos).view(B, H, N, D)
            h = tm(h.transpose(1, 2).reshape(B * N, H, D)).view(B, N, H, D).transpose(1, 2)
            out.append(h)
        return out

    def forward(self, batch: dict, horizon: int | None = None,
                cond: torch.Tensor | None = None) -> torch.Tensor:
        """Roll out our 11 players. Returns positions [B, H, 11, 2] in metres for
        frames 0 .. H-1 (frame 0 is the real start). cond [B, cond_dim]; if
        None, batch["cond"] is used (required when cond_dim > 0)."""
        pos, det = batch["pos"], batch["detected"]
        B, T, _, _ = pos.shape
        H = T if horizon is None else min(horizon, T)
        scale = SCALE.to(pos.device)
        ctx = self.encode_situation(batch, H)                         # L x [B, H, 12, D]
        ctx_pos = pos[:, :H, SITUATION] / scale
        team_e = self.team_emb(batch["team"][:, OURS])                # [B, 11, D]
        if self.cond_dim:
            cond = batch["cond"] if cond is None else cond
            team_e = team_e + self.style_in(cond)[:, None]
        gk = batch["is_gk"][:, OURS].float()
        n_ours = gk.shape[1]

        caches = [{} for _ in self.temporal]
        ours, prev = pos[:, 0, OURS], None
        out = [ours]
        for t in range(H - 1):
            if t == 0:
                observed, detected = torch.ones_like(gk), det[:, 0, OURS].float()
            else:
                # Our players after frame 0 are the model's own predictions: their real
                # detected flag would leak where the real player is (inside or outside the
                # camera view), so it is zeroed.
                observed, detected = torch.zeros_like(gk), torch.zeros_like(gk)
            f = node_features(ours, prev, gk, observed, detected, None, self.dt)
            h = self.inp(f) + team_e + self.time_emb.weight[t]
            npos = ours / scale
            for l, (sp, tm, cache) in enumerate(zip(self.spatial, self.temporal, caches)):
                h = sp(h, npos, ctx[l][:, t], ctx_pos[:, t])
                h = tm.step(h.reshape(B * n_ours, -1), cache).view(B, n_ours, -1)
            v = self.head(h) * self.v_scale                            # m/s
            prev = ours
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
