"""Pitch control (Spearman 2018) and Expected Threat weighting for our defending spells.

Pitch control: for every cell of a grid, the probability that the attacking team (the opponent; we defend)
gains control of the ball if it is played there now. Physics-based model of

  Spearman, W. (2018). Beyond Expected Goals. MIT Sloan Sports Analytics Conference.

with the parameter values of that paper (as also used in the open Friends of Tracking implementation):
  each player runs to the cell at max_speed after reaction_time, continuing his current velocity during the
  reaction; arrival is uncertain (logistic, tti_sigma); once there he controls the ball at rate lambda
  (keepers 3 x for the defending side); the ball travels at ball_speed in a straight line. The control of all
  players is integrated over time from the ball's arrival until it has converged. Attackers in an offside
  position (beyond the ball and the second-last defender, in our half) cannot control.

Expected Threat (xT): the value of having the ball in a zone, from

  Singh, K. (2019). Introducing Expected Threat (xT). https://karun.in/blog/expected-threat.html

The 12 x 8 grid Karun Singh publishes (open_xt_12x8_v1.json; columns along the pitch towards the goal attacked,
rows across) is downloaded on demand into data/cache/xt/ and cited; it is not part of the repository.
Interpolated bilinearly between cell centres (or nearest cell, interp="nearest").

Coordinates: metres, pitch centre at 0, we defend the goal at x = -L/2 (the opponent attacks towards -x).

  grid = Grid()                                           2 m cells over a 106 x 70 m box
  p_att = pitch_control(att, att_vel, dfd, dfd_vel, ball, grid)   [F, cells] attacking team's control
  xt = xt_surface(grid, L, W)                             [F, cells] (per pitch size)
  dangerous_space(p_att, xt, inside)                      share of the pitch's xT the opponent controls
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch

from tactical_toggle.data.load import CACHE_ROOT

XT_URL = "https://karun.in/blog/data/open_xt_12x8_v1.json"
XT_PATH = CACHE_ROOT / "xt" / "open_xt_12x8_v1.json"


@dataclass
class Params:
    """Spearman (2018) parameter values."""
    max_speed: float = 5.0            # m/s
    reaction_time: float = 0.7        # s
    tti_sigma: float = 0.45           # s, spread of the arrival time
    lambda_att: float = 4.3           # control rate, 1/s
    lambda_def: float = 4.3
    lambda_gk_factor: float = 3.0     # defending keeper (the attacking keeper is far away anyway)
    ball_speed: float = 15.0          # m/s
    dt: float = 0.04                  # s, integration step
    max_t: float = 4.0                # s after the ball's arrival (converged long before)


class Grid:
    """Cell centres [G, 2] of a regular grid over a box of length x width metres."""

    def __init__(self, cell: float = 2.0, length: float = 106.0, width: float = 70.0):
        self.cell = cell
        self.xs = np.arange(-length / 2 + cell / 2, length / 2, cell)
        self.ys = np.arange(-width / 2 + cell / 2, width / 2, cell)
        X, Y = np.meshgrid(self.xs, self.ys)                     # [ny, nx]
        self.shape = X.shape
        self.points = np.stack([X.ravel(), Y.ravel()], -1).astype(np.float32)

    def inside(self, L: np.ndarray, W: np.ndarray) -> np.ndarray:
        """[F, G] cells inside each frame's pitch."""
        p = self.points
        return (np.abs(p[None, :, 0]) <= L[:, None] / 2) & (np.abs(p[None, :, 1]) <= W[:, None] / 2)


def offside(att: torch.Tensor, dfd: torch.Tensor, ball: torch.Tensor) -> torch.Tensor:
    """[F, 11] attackers in an offside position (we defend -x): in our half, beyond the ball and beyond the
    second-last defender (keeper included)."""
    second_last = dfd[..., 0].sort(-1).values[:, 1]                  # second-smallest x
    x = att[..., 0]
    return (x < 0) & (x < ball[:, None, 0]) & (x < second_last[:, None])


@torch.no_grad()
def pitch_control(att, att_vel, dfd, dfd_vel, ball, grid: Grid, dfd_gk: int = 0, params: Params = Params(),
                  device="cpu", chunk: int = 32) -> np.ndarray:
    """Attacking team's control [F, G] of every grid cell. att, dfd [F, 11, 2] positions and velocities
    (m, m/s), ball [F, 2]; dfd_gk = index of the defending keeper."""
    P = params
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
    pts = t(grid.points)                                                # [G, 2]
    lam_def = torch.full((11,), P.lambda_def, device=device)
    lam_def[dfd_gk] *= P.lambda_gk_factor
    k = math.pi / math.sqrt(3) / P.tti_sigma
    steps = int(round(P.max_t / P.dt))
    out = []
    for s in range(0, len(att), chunk):
        a, av, d, dv, b = (t(x[s:s + chunk]) for x in (att, att_vel, dfd, dfd_vel, ball))

        def tti(pos, vel):                                              # [F, 11, G]
            r = pos + vel * P.reaction_time
            return P.reaction_time + torch.cdist(r, pts[None].expand(len(r), -1, -1)) / P.max_speed

        ta, td = tti(a, av), tti(d, dv)
        lam_a = torch.full(a.shape[:2], P.lambda_att, device=device)
        lam_a[offside(a, d, b)] = 0.0
        t_ball = torch.linalg.norm(pts[None] - b[:, None], dim=-1) / P.ball_speed       # [F, G]
        pa = torch.zeros_like(t_ball); pd = torch.zeros_like(t_ball)
        for i in range(1, steps + 1):
            tt = (t_ball + i * P.dt)[:, None]                            # [F, 1, G]
            rem = (1 - pa - pd).clamp(min=0)
            ia = torch.sigmoid(k * (tt - ta)) * lam_a[..., None]
            idf = torch.sigmoid(k * (tt - td)) * lam_def[None, :, None]
            pa = pa + rem * ia.sum(1) * P.dt
            pd = pd + rem * idf.sum(1) * P.dt
        out.append((pa / (pa + pd).clamp(min=1e-6)).cpu().numpy())      # renormalise the small unconverged rest
    return np.concatenate(out)


def velocities(pos: np.ndarray, fmask: np.ndarray, prev: np.ndarray | None = None, prev_ok: np.ndarray | None = None,
               fps: float = 5.0, max_speed: float = 12.0) -> np.ndarray:
    """Velocities [n, T, N, 2] (m/s) from positions [n, T, N, 2] and tracked frames fmask [n, T]: central
    differences, one-sided at the ends of the tracked run; frame 0 also uses the frame before the anchor where
    available (prev [n, N, 2], prev_ok [n, N]); 0 where neither neighbour is tracked."""
    n, T, N, _ = pos.shape
    has_next = np.zeros((n, T, N), bool); has_next[:, :-1] = (fmask[:, 1:] & fmask[:, :-1])[..., None]
    has_prev = np.zeros((n, T, N), bool); has_prev[:, 1:] = (fmask[:, 1:] & fmask[:, :-1])[..., None]
    fwd = np.zeros_like(pos); fwd[:, :-1] = (pos[:, 1:] - pos[:, :-1]) * fps
    bwd = np.zeros_like(pos); bwd[:, 1:] = (pos[:, 1:] - pos[:, :-1]) * fps
    if prev is not None:
        has_prev[:, 0] = prev_ok & fmask[:, :1]
        bwd[:, 0] = (pos[:, 0] - prev) * fps
    hn, hp = has_next[..., None], has_prev[..., None]
    v = np.where(hn & hp, (fwd + bwd) / 2, np.where(hn, fwd, np.where(hp, bwd, 0.0)))
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(s > max_speed, v / np.maximum(s, 1e-6) * max_speed, v).astype(np.float32)


def load_xt() -> np.ndarray:
    """Karun Singh's open xT grid [8, 12] (rows across the pitch, columns towards the goal attacked);
    downloaded on demand."""
    if not XT_PATH.exists():
        XT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(XT_URL, timeout=30) as r:
            XT_PATH.write_bytes(r.read())
    g = np.array(json.loads(XT_PATH.read_text()), dtype=np.float32)
    assert g.shape == (8, 12), g.shape
    return g


def xt_surface(grid: Grid, L: np.ndarray, W: np.ndarray, interp: str = "linear") -> np.ndarray:
    """[F, G] xT of each cell for an opponent attacking towards -x, per pitch size (L, W [F])."""
    g = load_xt()
    ny, nx = g.shape
    p = grid.points
    u = (L[:, None] / 2 - p[None, :, 0]) / L[:, None] * nx - 0.5         # column coordinate (towards -x)
    v = (p[None, :, 1] + W[:, None] / 2) / W[:, None] * ny - 0.5         # row coordinate
    u, v = np.clip(u, 0, nx - 1), np.clip(v, 0, ny - 1)
    if interp == "nearest":
        return g[np.rint(v).astype(int), np.rint(u).astype(int)]
    u0, v0 = np.floor(u).astype(int).clip(0, nx - 2), np.floor(v).astype(int).clip(0, ny - 2)
    fu, fv = u - u0, v - v0
    return ((1 - fu) * (1 - fv) * g[v0, u0] + fu * (1 - fv) * g[v0, u0 + 1]
            + (1 - fu) * fv * g[v0 + 1, u0] + fu * fv * g[v0 + 1, u0 + 1])


def dangerous_space(p_att: np.ndarray, xt: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """[F] share of the pitch's total xT that the opponent controls."""
    w = xt * inside
    return (p_att * w).sum(1) / w.sum(1)
