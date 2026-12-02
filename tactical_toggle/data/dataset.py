"""PyTorch dataset of defending windows (stage 1 forecaster and stage 2 translator).

Each item is one window from the catalogue, cut from the 5 fps frame store and
rotated so the defending team ("ours") always defends the left goal (x < 0).

Node order (23 nodes, fixed for the whole window):
  0..10   our players, keeper first, then by player ID
  11..21  their players, keeper first, then by player ID
  22      the ball
Node i is the same real player in every frame of the window ("track i =
player i"). Windows where a team's 11 players change during the window
(a substitution, a player missing from tracking) are dropped and counted.
So are windows where any player moves faster than `max_step_speed` (12 m/s)
between two frames: the fastest A-League player reaches 8.97 m/s, so such
steps are tracking artefacts, e.g. extrapolated positions snapping back when
players are detected again (seen at a second-half kick-off).

Item (T = max_frames = 50 at 5 fps; frames after n_frames are padding, zeros):
  pos         float32 [T, 23, 2]  x, y in metres, rotated
  ball_z      float32 [T]         ball height (0 where unknown)
  detected    bool    [T, 23]     position seen by the camera, not estimated
  frame_mask  bool    [T]         real frame (True) or padding (False)
  team        int64   [23]        0 ours, 1 theirs, 2 ball
  is_gk       bool    [23]
  player_id   int64   [23]        SkillCorner IDs, -1 for the ball
  pitch       float32 [2]         pitch length and width in metres
  index       int64               row in `dataset.windows`

No warm-up: nothing before the window's first frame is included (PLAN.md section 3).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from tactical_toggle.data.frames import BALL_ID, load_frame_store
from tactical_toggle.data.load import load_meta, players
from tactical_toggle.data.splits import load_split
from tactical_toggle.data.windows import load_windows

N_PLAYERS = 11
N_NODES = 2 * N_PLAYERS + 1
OURS, THEIRS, BALL = slice(0, 11), slice(11, 22), 22


class _MatchArrays:
    """One match's frame store as dense arrays [frame, object]."""

    def __init__(self, match_id: int):
        st = load_frame_store(match_id)
        self.frames = pd.Index(np.sort(st["frame"].unique()))
        self.ids = pd.Index(np.sort(st["player_id"].unique()))
        r, c = self.frames.get_indexer(st["frame"]), self.ids.get_indexer(st["player_id"])
        shape = (len(self.frames), len(self.ids))
        self.x = np.full(shape, np.nan, np.float32)
        self.y = np.full(shape, np.nan, np.float32)
        self.z = np.full(shape, np.nan, np.float32)
        self.det = np.zeros(shape, bool)
        self.x[r, c], self.y[r, c], self.z[r, c] = st["x"], st["y"], st["z"]
        self.det[r, c] = st["is_detected"]
        self.team = st.groupby("player_id")["team_id"].first().reindex(self.ids).to_numpy()
        meta = load_meta(match_id)
        roles = players(meta).set_index("player_id")["role"]
        self.is_gk = (roles.reindex(self.ids) == "GK").to_numpy()
        self.pitch = np.array([meta["pitch_length"], meta["pitch_width"]], np.float32)


def _order(cols: np.ndarray, ids: np.ndarray, is_gk: np.ndarray, x0: np.ndarray, deepest_low: bool):
    """Keeper first, then by player ID. Without a listed keeper (e.g. a substitute
    keeper, listed as SUB), the deepest player is taken as the keeper."""
    gk = np.flatnonzero(is_gk[cols])
    k = gk[0] if len(gk) == 1 else (np.argmin(x0) if deepest_low else np.argmax(x0))
    rest = [i for i in np.argsort(ids[cols]) if i != k]
    return cols[[k, *rest]], len(gk) == 1


class WindowDataset(Dataset):
    def __init__(self, windows: pd.DataFrame, max_frames: int = 50, max_step_speed: float = 12.0,
                 dt: float = 0.2):
        self.max_frames = T = max_frames
        windows = windows.reset_index(drop=True)
        n = len(windows)
        pos = np.zeros((n, T, N_NODES, 2), np.float32)
        ball_z = np.zeros((n, T), np.float32)
        det = np.zeros((n, T, N_NODES), bool)
        fmask = np.zeros((n, T), bool)
        team = np.tile(np.r_[np.zeros(11), np.ones(11), 2].astype(np.int64), (n, 1))
        is_gk = np.zeros((n, N_NODES), bool)
        pid = np.full((n, N_NODES), BALL_ID, np.int64)
        pitch = np.zeros((n, 2), np.float32)
        keep = np.zeros(n, bool)
        reason = np.full(n, "", object)
        gk_listed = np.zeros(n, bool)

        for mid, rows in windows.groupby("match_id").groups.items():
            m = _MatchArrays(mid)
            ball_col = m.ids.get_loc(BALL_ID)
            for i in rows:
                w = windows.loc[i]
                nf = int(w["n_frames"])
                if nf > T:
                    raise ValueError(f"{w['window_id']}: {nf} frames > max_frames {T}")
                r0 = m.frames.get_loc(w["first_frame"])
                rs = slice(r0, r0 + nf)
                if m.frames[r0 + nf - 1] != w["last_frame"]:
                    raise ValueError(f"{w['window_id']}: frames are not continuous")
                sign = -1.0 if w["flip"] else 1.0

                cols = {}
                for side, team_id in (("ours", w["team_id"]), ("theirs", w["opponent_id"])):
                    on = (m.team == team_id) & ~np.isnan(m.x[r0])
                    c = np.flatnonzero(on)
                    if len(c) != N_PLAYERS:
                        reason[i] = f"{side}: {len(c)} players at first frame"
                    elif np.isnan(m.x[rs][:, c]).any():
                        reason[i] = f"{side}: players change during window"
                    cols[side] = c
                ball_ok = not np.isnan(m.x[rs, ball_col]).any()
                if not reason[i] and not ball_ok:
                    reason[i] = "ball missing"
                if reason[i]:
                    continue
                pc = np.r_[cols["ours"], cols["theirs"]]
                if nf > 1:
                    v = np.hypot(np.diff(m.x[rs][:, pc], axis=0), np.diff(m.y[rs][:, pc], axis=0)) / dt
                    if v.max() > max_step_speed:
                        reason[i] = f"player step > {max_step_speed:g} m/s"
                        continue

                x0 = sign * m.x[r0]
                ours, gk_listed[i] = _order(cols["ours"], m.ids.to_numpy(), m.is_gk, x0[cols["ours"]], True)
                theirs, _ = _order(cols["theirs"], m.ids.to_numpy(), m.is_gk, x0[cols["theirs"]], False)
                order = np.r_[ours, theirs, ball_col]

                pos[i, :nf, :, 0] = sign * m.x[rs][:, order]
                pos[i, :nf, :, 1] = sign * m.y[rs][:, order]
                ball_z[i, :nf] = np.nan_to_num(m.z[rs, ball_col])
                det[i, :nf] = m.det[rs][:, order]
                fmask[i, :nf] = True
                is_gk[i, [0, 11]] = True
                pid[i, :22] = m.ids.to_numpy()[order[:22]]
                pitch[i] = m.pitch
                keep[i] = True

        self.dropped = windows.loc[~keep].assign(reason=reason[~keep])
        self.windows = windows.loc[keep].assign(gk_listed=gk_listed[keep]).reset_index(drop=True)
        k = keep
        self.pos, self.ball_z, self.det, self.fmask = (torch.from_numpy(a[k]) for a in (pos, ball_z, det, fmask))
        self.team, self.is_gk, self.pid, self.pitch = (torch.from_numpy(a[k]) for a in (team, is_gk, pid, pitch))

    @classmethod
    def from_split(cls, split: str, part: str, **kw) -> "WindowDataset":
        """e.g. WindowDataset.from_split('stage1', 'train') or ('stage2_mariners', 'val_D')."""
        ids = load_split(split)[part]
        cat = load_windows().set_index("window_id").loc[ids].reset_index()
        return cls(cat, **kw)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        return {"pos": self.pos[i], "ball_z": self.ball_z[i], "detected": self.det[i],
                "frame_mask": self.fmask[i], "team": self.team[i], "is_gk": self.is_gk[i],
                "player_id": self.pid[i], "pitch": self.pitch[i], "index": i}


def check(ds: WindowDataset, name: str, dt: float = 0.2) -> dict:
    """Numbers to sanity-check a dataset."""
    m = ds.fmask
    pos = ds.pos
    step = (pos[:, 1:] - pos[:, :-1]).norm(dim=-1) / dt              # [N, T-1, 23]
    both = (m[:, 1:] & m[:, :-1])[..., None].expand_as(step)
    speed_players = step[..., :22][both[..., :22]]
    return {
        "split": name, "windows": len(ds) + len(ds.dropped), "kept": len(ds),
        "dropped": len(ds.dropped),
        "drop_reasons": ds.dropped["reason"].value_counts().to_dict(),
        "padded_share": float((~m).any(1).float().mean()),
        "our_gk_x_mean": float(pos[:, 0, 0, 0].mean()),
        "their_gk_x_mean": float(pos[:, 0, 11, 0].mean()),
        "our_gk_deepest_share": float((pos[:, 0, 0, 0] <= pos[:, 0, OURS, 0].min(1).values).float().mean()),
        "gk_listed_share": float(ds.windows["gk_listed"].mean()),
        "player_speed_p99_9": float(np.quantile(speed_players.numpy(), 0.999)),
        "player_speed_max": float(speed_players.max()),
        "detected_share": float(ds.det[..., :22][m].float().mean()),
        "padding_zero": bool((pos[~m] == 0).all()),
    }


def main():
    import json
    for part in ("train", "val"):
        ds = WindowDataset.from_split("stage1", part)
        print(json.dumps(check(ds, f"stage1 {part}"), indent=1))


if __name__ == "__main__":
    main()
