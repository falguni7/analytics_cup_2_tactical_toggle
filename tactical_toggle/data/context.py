"""Match context of a window at its first frame (PLAN.md section 3).

7 numbers per window, all known at the window's first frame:
  minute / 90          match clock (second half starts at 45; added time > 0.5 / 1.0)
  game state, 5 flags  score difference from the defending team's side,
                       capped at -2 .. +2, one-hot (-2, -1, 0, +1, +2)
  home                 1 if the defending team is the home team

The score comes from the running `team_score` / `opponent_team_score` of the
dynamic events (the last event starting at or before the window's first
frame; 0-0 before the first event). Checked against match.json: final score
right in 19 of 20 matches (1899585 misses a late goal).

  x = context(windows)             # [n, 7]
  x = context(windows, diff=+1)    # same, game state forced to +1 (what-if)

Per-match score tables are cached in data/cache/context/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tactical_toggle.data.load import CACHE_ROOT, load_events, load_meta

N_CONTEXT = 7
STATES = (-2, -1, 0, 1, 2)
CACHE = CACHE_ROOT / "context"
VERSION = 1


def score_table(match_id: int) -> pd.DataFrame:
    """frame_start, home_score, away_score after each scored event, sorted."""
    path = CACHE / f"{match_id}.v{VERSION}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    home = load_meta(match_id)["home_team"]["id"]
    ev = load_events(match_id).dropna(subset=["team_score"]).sort_values("frame_start")
    is_home = ev["team_id"] == home
    out = pd.DataFrame({
        "frame_start": ev["frame_start"].astype(np.int64),
        "home_score": np.where(is_home, ev["team_score"], ev["opponent_team_score"]).astype(np.int64),
        "away_score": np.where(is_home, ev["opponent_team_score"], ev["team_score"]).astype(np.int64),
    })
    CACHE.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def score_diff(windows: pd.DataFrame) -> np.ndarray:
    """Score difference (defending team minus opponent) at each window's first frame."""
    w = windows.reset_index(drop=True)
    out = np.zeros(len(w), np.int64)
    for mid, idx in w.groupby("match_id").groups.items():
        st = score_table(mid)
        home = load_meta(mid)["home_team"]["id"]
        sub = w.loc[idx]
        j = np.searchsorted(st["frame_start"].to_numpy(), sub["first_frame"].to_numpy(), side="right") - 1
        hs = np.where(j >= 0, st["home_score"].to_numpy()[j.clip(0)], 0)
        as_ = np.where(j >= 0, st["away_score"].to_numpy()[j.clip(0)], 0)
        out[np.asarray(idx)] = np.where(sub["team_id"].to_numpy() == home, hs - as_, as_ - hs)
    return out


def is_home(windows: pd.DataFrame) -> np.ndarray:
    homes = {m: load_meta(m)["home_team"]["id"] for m in windows["match_id"].unique()}
    return (windows["team_id"].to_numpy() == windows["match_id"].map(homes).to_numpy()).astype(np.float32)


def context(windows: pd.DataFrame, diff: int | None = None, minute: float | None = None) -> np.ndarray:
    """[n, 7]; diff / minute override the real game state / clock (what-if tests)."""
    n = len(windows)
    d = score_diff(windows) if diff is None else np.full(n, diff)
    gs = (np.clip(d, -2, 2)[:, None] == np.array(STATES)[None]).astype(np.float32)
    mins = windows["minute"].to_numpy(np.float32) if minute is None else np.full(n, minute, np.float32)
    return np.concatenate([mins[:, None] / 90, gs, is_home(windows)[:, None]], axis=1).astype(np.float32)
