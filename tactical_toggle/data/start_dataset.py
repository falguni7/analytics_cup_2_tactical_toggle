"""Defending spell starts as tensors: stage 2 samples and stage 1 windows from the anchor.

One item per usable start (`starts.load_starts`, `anchor_ok`), rotated so we
defend the left goal, as in `WindowDataset`:

  stage 2 (the start model), at the anchor frame:
    target   our 11 (keeper first; the outfield order is arbitrary and the
             model must not depend on it)
    inputs   opponents and ball: position, velocity (backward difference to
             the frame 0.2 s before the anchor; 0 and flagged where that frame
             is missing), keeper / detected flags, ball height; start type
             (one-hot, START_TYPES); loss location (ball at the end of our
             last possession, open play only) with a flag; the conditioning
             vector [style | context | system] comes from stage 1's
             `Conditioning` on `self.windows` (first_frame = anchor)
  stage 1 (rolling a start out): the same attributes as `WindowDataset`
    (pos, ball_z, det, fmask, team, is_gk, pid, pitch), frame 0 = the anchor,
    up to 50 frames, cut short where a player or the ball goes missing or a
    step is faster than 12 m/s. So `train_stage1.tensors`, `rollout` and
    `baselines.table` work on it unchanged.

Starts without 11 players per side or without the ball at the anchor are
dropped and counted in `self.dropped`.

`from_starts(offsets=...)` also gives windows that begin a little after the
anchor (stage 1 fine-tuning on the start of defending spells): each offset
(seconds, multiple of 0.2) moves `anchor_frame` later, shortens `after_s`, and
keeps the window only if at least `MIN_AFTER_S` of tracking remains. Column
`offset_s`; window ids `<spell>_start` (offset 0) or `<spell>_start+<offset>`.
Only stage 1 attributes are meaningful for offsets > 0 (the start-model
inputs, e.g. the start type and loss location, still describe the anchor).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from tactical_toggle.data.dataset import N_NODES, N_PLAYERS, _MatchArrays, _order
from tactical_toggle.data.frames import BALL_ID, STEP, load_frame_store
from tactical_toggle.data.starts import FPS, MIN_AFTER_S, joint_part, load_starts

START_TYPES = ("open play: pass", "open play: possession loss", "open play: clearance",
               "open play: shot or other", "unclear", "throw-in", "goal kick", "free kick", "corner",
               "kick-off", "penalty")
SCALE = torch.tensor([52.5, 34.0])          # as the stage 1 node features
V_SCALE = 10.0
N_EXTRA = len(START_TYPES) + 3               # start type + loss x, y, flag
DT = 0.2


def start_type_index(t: str) -> int:
    if t in ("open play: shot", "open play: other"):
        t = "open play: shot or other"
    return START_TYPES.index(t)


class StartDataset:
    def __init__(self, starts: pd.DataFrame, max_frames: int = 50, max_step_speed: float = 12.0):
        starts = starts.reset_index(drop=True)
        n, T = len(starts), max_frames
        pos = np.zeros((n, T, N_NODES, 2), np.float32)
        ball_z = np.zeros((n, T), np.float32)
        det = np.zeros((n, T, N_NODES), bool)
        fmask = np.zeros((n, T), bool)
        prev = np.zeros((n, N_NODES, 2), np.float32)
        prev_ok = np.zeros((n, N_NODES), bool)
        team = np.tile(np.r_[np.zeros(11), np.ones(11), 2].astype(np.int64), (n, 1))
        is_gk = np.zeros((n, N_NODES), bool)
        pid = np.full((n, N_NODES), BALL_ID, np.int64)
        pitch = np.zeros((n, 2), np.float32)
        loss = np.zeros((n, 2), np.float32)
        loss_ok = np.zeros(n, bool)
        minute = np.zeros(n, np.float32)
        keep = np.zeros(n, bool)
        reason = np.full(n, "", object)

        for mid, rows in starts.groupby("match_id").groups.items():
            m = _MatchArrays(mid)
            times = load_frame_store(mid).groupby("frame")["time_s"].first()
            ball_col = m.ids.get_loc(BALL_ID)
            for i in rows:
                s = starts.loc[i]
                a = int(s["anchor_frame"])
                if a not in m.frames:
                    reason[i] = "anchor not in frame store"
                    continue
                r0 = m.frames.get_loc(a)
                cols = {}
                for side, team_id in (("ours", s["team_id"]), ("theirs", s["opponent_id"])):
                    cols[side] = np.flatnonzero((m.team == team_id) & ~np.isnan(m.x[r0]))
                    if len(cols[side]) != N_PLAYERS:
                        reason[i] = f"{side}: {len(cols[side])} players at the anchor"
                if not reason[i] and np.isnan(m.x[r0, ball_col]):
                    reason[i] = "ball missing at the anchor"
                if reason[i]:
                    continue
                sign = -1.0 if s["flip"] else 1.0
                x0 = sign * m.x[r0]
                ours, _ = _order(cols["ours"], m.ids.to_numpy(), m.is_gk, x0[cols["ours"]], True)
                theirs, _ = _order(cols["theirs"], m.ids.to_numpy(), m.is_gk, x0[cols["theirs"]], False)
                order = np.r_[ours, theirs, ball_col]

                # stage 1 window from the anchor: contiguous frames, everyone present, no jumps
                last = min(a + int(round(s["after_s"] * 10)), a + STEP * (T - 1))   # end of the tracked segment
                nf = 1
                while (nf < T and r0 + nf < len(m.frames) and m.frames[r0 + nf] == a + STEP * nf
                       and m.frames[r0 + nf] <= last):
                    xs, ys = m.x[r0 + nf, order], m.y[r0 + nf, order]
                    if np.isnan(xs).any():
                        break
                    step = np.hypot(xs[:22] - m.x[r0 + nf - 1, order[:22]], ys[:22] - m.y[r0 + nf - 1, order[:22]])
                    if step.max() / DT > max_step_speed:
                        break
                    nf += 1
                rs = slice(r0, r0 + nf)
                pos[i, :nf, :, 0] = sign * m.x[rs][:, order]
                pos[i, :nf, :, 1] = sign * m.y[rs][:, order]
                ball_z[i, :nf] = np.nan_to_num(m.z[rs, ball_col])
                det[i, :nf] = m.det[rs][:, order]
                fmask[i, :nf] = True

                # the frame 0.2 s before the anchor, for velocities
                if r0 > 0 and m.frames[r0 - 1] == a - STEP:
                    px, py = m.x[r0 - 1, order], m.y[r0 - 1, order]
                    ok = ~np.isnan(px)
                    if ok.any():
                        step = np.hypot(px - m.x[r0, order], py - m.y[r0, order]) / DT
                        ok &= ~(step > max_step_speed) | (np.arange(N_NODES) == 22)
                    prev[i, ok, 0], prev[i, ok, 1] = sign * px[ok], sign * py[ok]
                    prev_ok[i] = ok

                lf = s["loss_frame"]
                if lf == lf:
                    lf = int(lf) + int(lf) % STEP
                    if lf in m.frames and not np.isnan(m.x[m.frames.get_loc(lf), ball_col]):
                        r = m.frames.get_loc(lf)
                        loss[i] = sign * m.x[r, ball_col], sign * m.y[r, ball_col]
                        loss_ok[i] = True
                minute[i] = times.get(a, np.nan) / 60
                is_gk[i, [0, 11]] = True
                pid[i, :22] = m.ids.to_numpy()[order[:22]]
                pitch[i] = m.pitch
                keep[i] = True

        self.dropped = starts.loc[~keep].assign(reason=reason[~keep])
        w = starts.loc[keep].copy()
        w["minute"] = minute[keep]
        w["first_frame"] = w["anchor_frame"].astype(np.int64)
        w["n_frames"] = fmask[keep].sum(1)
        if "offset_s" not in w:
            w["offset_s"] = 0.0
        w["window_id"] = w["spell_id"] + "_start" + w["offset_s"].map(lambda o: f"+{o:.1f}" if o else "")
        if "part" not in w:
            w["part"] = joint_part(w)
        self.windows = w.reset_index(drop=True)
        k = keep
        t = torch.from_numpy
        self.pos, self.ball_z, self.det, self.fmask = (t(x[k]) for x in (pos, ball_z, det, fmask))
        self.team, self.is_gk, self.pid, self.pitch = (t(x[k]) for x in (team, is_gk, pid, pitch))
        self.prev, self.prev_ok, self.loss, self.loss_ok = (t(x[k]) for x in (prev, prev_ok, loss, loss_ok))
        self.type_idx = torch.as_tensor([start_type_index(x) for x in self.windows["start_type"]])

    @classmethod
    def from_starts(cls, fold: str = "sydney", parts=("train", "val"), offsets=(0.0,), **kw) -> "StartDataset":
        st = load_starts()
        st = st[st["anchor_ok"] & (st["pool"] != "excluded")].copy()
        st["part"] = joint_part(st, fold)
        st = st[st["part"].isin(parts)]
        rows = []
        for off in offsets:
            step = int(round(off * FPS))
            if step % STEP:
                raise ValueError(f"offset {off} s is not a multiple of {STEP / FPS} s")
            o = st.assign(anchor_frame=st["anchor_frame"] + step, after_s=st["after_s"] - off, offset_s=float(off))
            rows.append(o[o["after_s"] >= MIN_AFTER_S])
        return cls(pd.concat(rows, ignore_index=True), **kw)

    def __len__(self):
        return len(self.windows)

    def subset(self, mask) -> "StartDataset":
        """A copy with only the rows where mask is True."""
        mask = torch.as_tensor(np.asarray(mask), dtype=torch.bool)
        new = object.__new__(StartDataset)
        new.dropped = self.dropped
        new.windows = self.windows.loc[mask.numpy()].reset_index(drop=True)
        for k in ("pos", "ball_z", "det", "fmask", "team", "is_gk", "pid", "pitch", "prev", "prev_ok",
                  "loss", "loss_ok", "type_idx"):
            setattr(new, k, getattr(self, k)[mask])
        return new

    def features(self, device) -> dict[str, torch.Tensor]:
        """Stage 2 tensors, normalised as stage 1's node features.

        opp [n, 11, 7]  x, y, vx, vy, velocity known, keeper, detected
        ball [n, 7]     x, y, vx, vy, velocity known, height / 10, detected
        extra [n, N_EXTRA]  start type one-hot, loss x, y, loss known
        target [n, 11, 2], target_det [n, 11]"""
        a = self.pos[:, 0]
        vel = torch.where(self.prev_ok[..., None], (a - self.prev) / DT, torch.zeros_like(a))
        node = torch.cat([a / SCALE, vel / V_SCALE, self.prev_ok[..., None].float()], -1)      # [n, 23, 5]
        opp = torch.cat([node[:, 11:22], self.is_gk[:, 11:22, None].float(),
                         self.det[:, 0, 11:22, None].float()], -1)
        ball = torch.cat([node[:, 22], self.ball_z[:, :1] / 10, self.det[:, 0, 22:23].float()], -1)
        onehot = torch.nn.functional.one_hot(self.type_idx, len(START_TYPES)).float()
        extra = torch.cat([onehot, self.loss / SCALE * self.loss_ok[:, None], self.loss_ok[:, None].float()], -1)
        out = {"opp": opp, "ball": ball, "extra": extra, "target": a[:, :11] / SCALE,
               "target_det": self.det[:, 0, :11]}
        return {k: v.to(device) for k, v in out.items()}


def mirror_features(batch: dict, flip: torch.Tensor) -> dict:
    """y -> -y for the rows in flip (positions, velocities, loss location)."""
    if not flip.any():
        return batch
    sgn = torch.where(flip.to(batch["target"].device), -1.0, 1.0)
    b = {k: v.clone() if k in ("opp", "ball", "target", "extra", "home") else v for k, v in batch.items()}
    for j in (1, 3):                                   # y and vy
        b["opp"][..., j] *= sgn[:, None]
        b["ball"][:, j] *= sgn
    b["target"][..., 1] *= sgn[:, None]
    if "home" in b:                                    # templates are symmetric: the mirrored home is a slot too
        b["home"][..., 1] *= sgn[:, None]
    b["extra"][:, len(START_TYPES) + 1] *= sgn
    return b
