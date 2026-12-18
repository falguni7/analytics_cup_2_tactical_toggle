"""Longer than ten seconds: chain stage 1 rollouts over a whole defending spell.

The forecaster rolls out 50 frames (0-9.8 s at 5 fps) from one start. To follow a spell further, it is cut
into legs that overlap by one frame: leg j covers frames 49j .. 49j + 49, so leg j + 1 starts at the frame
where leg j ends. Leg 0 starts from the start (real or sampled); every later leg starts from the previous
leg's last predicted frame, with the real opponents and ball of that leg replayed. The model was trained on
windows starting anywhere inside a spell (every second), each from one frame without history, so a leg
start looks like a training start; what is new is that the start is the model's own prediction.

A chain stops where the spell's tracking ends, after the last leg, or at the first leg the dataset drops
(a substitution or a player or the ball missing from tracking inside it).

Legs come from either
  start_legs(base, fold, part, n_legs)     spell starts (StartDataset, anchor + 9.8 s, + 19.6 s, ...):
                                           the toggle card
  window_legs(first, max_s)                window catalogue rows starting a tracked segment: the check
                                           tactical_toggle/evaluate_chain.py

  legs = start_legs(ds, "sydney", "val", 3)
  pred, real, fmask = chained_rollout(model, cond, legs, starts, token, device)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tactical_toggle.data.dataset import WindowDataset, _MatchArrays
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.data.windows import load_windows
from tactical_toggle.train_stage1 import rollout, tensors

LEG = 49                                 # frames a leg advances (its 50 frames overlap the next by one)
FPS = 5


class Legs:
    """datasets[j]: the dataset of leg j; chain[j]: for each of its rows, the chain (row of leg 0's
    dataset, or of the base) it continues; n: number of chains."""

    def __init__(self, datasets: list, chain: list, n: int):
        self.datasets, self.chain, self.n = datasets, chain, n

    @property
    def frames(self) -> int:
        return len(self.datasets) * LEG + 1


def start_legs(base: StartDataset, fold: str, part: str, n_legs: int = 3) -> Legs:
    """Legs of the spells in `base` (offset-0 starts): leg 0 is `base`, leg j the same spells' starts
    moved j * 9.8 s later (StartDataset offsets)."""
    datasets, chain = [base], [np.arange(len(base))]
    if n_legs > 1:
        later = StartDataset.from_starts(fold, parts=(part,), offsets=[round(j * LEG / FPS, 1) for j in range(1, n_legs)])
        row_of = {s: i for i, s in enumerate(base.windows["spell_id"])}
        for j in range(1, n_legs):
            w = later.windows
            m = np.isclose(w["offset_s"].to_numpy(), j * LEG / FPS) & w["spell_id"].isin(row_of).to_numpy()
            d = later.subset(m)
            datasets.append(d)
            chain.append(d.windows["spell_id"].map(row_of).to_numpy(dtype=int))   # int even when empty
    return Legs(datasets, chain, len(base))


def window_legs(first: pd.DataFrame, max_s: float = 30.0) -> Legs:
    """Legs of each catalogue window in `first` (a window starting a tracked segment), up to max_s seconds
    or the segment's end."""
    cat = load_windows()
    seg_end = cat.groupby(["spell_id", "segment"])["last_frame"].max()
    n_legs = int(np.ceil(max_s * FPS / LEG))
    rows = []
    for mid, g in first.reset_index(drop=True).groupby("match_id"):
        frames = _MatchArrays(mid).frames
        for i, w in g.iterrows():
            r0 = frames.get_loc(w["first_frame"])
            r_end = min(frames.get_loc(seg_end[(w["spell_id"], w["segment"])]), r0 + int(max_s * FPS))
            for j in range(n_legs):
                a = r0 + j * LEG
                b = min(a + LEG, r_end)                       # last row of the leg
                if b <= a:
                    break
                rows.append({**w.to_dict(), "window_id": f"{w['window_id']}_leg{j}", "leg": j, "chain": i,
                             "first_frame": int(frames[a]), "last_frame": int(frames[b]),
                             "n_frames": b - a + 1, "padded": (b - a + 1) < LEG + 1,
                             "minute": float(w["minute"]) + j * LEG / FPS / 60})
    ds = WindowDataset(pd.DataFrame(rows))
    w = ds.windows
    datasets, chain = [], []
    for j in sorted(w["leg"].unique()):
        rows_j = np.flatnonzero((w["leg"] == j).to_numpy())
        datasets.append(_subset(ds, rows_j))
        chain.append(w["chain"].to_numpy()[rows_j])
    return Legs(datasets, chain, len(first))


def chained_rollout(model, cond, legs: Legs, starts: torch.Tensor | None, token: float | None, device,
                    restart_real: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chained rollouts over each chain.

    starts [n chains, K, 11, 2] in metres (None: each chain's real first frame, K = 1); token: the system
    token for every leg (None: the real one). restart_real: every leg starts from its real first frame (no
    chaining; a reference for the drift chaining adds). Returns predicted [n, K, F, 11, 2], real (all 23
    nodes) [n, F, 23, 2] and the frames covered [n, F] (F = legs * 49 + 1)."""
    n, F = legs.n, legs.frames
    K = 1 if starts is None else starts.shape[1]
    pred = np.full((n, K, F, 11, 2), np.nan, np.float32)
    real = np.zeros((n, F, 23, 2), np.float32)
    fmask = np.zeros((n, F), bool)
    alive = np.ones(n, bool)
    current = None if starts is None else starts.numpy().astype(np.float32)
    for j, (ds, ch) in enumerate(zip(legs.datasets, legs.chain)):
        rows = np.flatnonzero(alive[ch])
        alive[np.setdiff1d(np.arange(n), ch[rows])] = False   # a dropped leg ends its chain
        if len(rows) == 0:
            break
        chains = ch[rows]
        sub = _subset(ds, rows)
        base = {**tensors(sub, device), **cond.data(sub, system=token)}
        data = {k: v.repeat_interleave(K, 0) for k, v in base.items()}
        if current is not None and not (restart_real and j > 0):
            pos, det = data["pos"].clone(), data["detected"].clone()
            pos[:, 0, :11] = torch.as_tensor(current[chains].reshape(-1, 11, 2), device=device)
            det[:, 0, :11] = True
            data.update(pos=pos, detected=det)
        out = rollout(model, data).numpy().reshape(len(rows), K, -1, 11, 2)
        fm = sub.fmask.numpy()
        k0 = 1 if j > 0 else 0                                 # a leg's frame 0 is the previous leg's last
        for r, c in enumerate(chains):
            nf = int(fm[r].sum())
            t0 = j * LEG
            t1 = min(t0 + nf, F)
            pred[c, :, t0 + k0:t1] = out[r, :, k0:t1 - t0]
            real[c, t0 + k0:t1] = sub.pos[r, k0:t1 - t0].numpy()
            fmask[c, t0:t1] = True
            if nf < LEG + 1:
                alive[c] = False                               # tracking ends inside this leg
        if current is None:
            current = np.full((n, K, 11, 2), np.nan, np.float32)
        current[chains] = out[:, :, LEG]
    # frames after a chain's end hold its last prediction (masked out by fmask, but finite, as the
    # padding of a single rollout is, so sums over masked frames stay finite)
    for t in range(1, F):
        gap = np.isnan(pred[:, :, t, 0, 0])
        pred[:, :, t][gap] = pred[:, :, t - 1][gap]
    return pred, real, fmask


def _subset(ds, rows: np.ndarray):
    """Some rows (sorted) of a WindowDataset or StartDataset."""
    if isinstance(ds, StartDataset):
        m = np.zeros(len(ds), bool)
        m[rows] = True
        return ds.subset(m)
    s = object.__new__(WindowDataset)
    s.max_frames = ds.max_frames
    s.windows = ds.windows.iloc[rows].reset_index(drop=True)
    idx = torch.as_tensor(rows)
    s.pos, s.ball_z, s.det, s.fmask = ds.pos[idx], ds.ball_z[idx], ds.det[idx], ds.fmask[idx]
    s.team, s.is_gk, s.pid, s.pitch = ds.team[idx], ds.is_gk[idx], ds.pid[idx], ds.pitch[idx]
    return s
