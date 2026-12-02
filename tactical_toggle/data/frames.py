"""Frame store: tracking at 5 fps with players and ball in one long table, per match.

One row per object per kept frame:
  frame, period, time_s, player_id, team_id, x, y, z, is_detected
The ball has player_id = team_id = BALL_ID and a z coordinate; players have z = NaN.
Coordinates are raw (not rotated); `defends_left` in load.py says when to flip.

Built from the parsed tracking cache and cached itself under data/cache/frames/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tactical_toggle.data.load import CACHE_ROOT, FPS, load_meta, load_tracking, players

STEP = 2                 # keep every 2nd frame: 10 fps -> 5 fps
STORE_FPS = FPS // STEP  # 5
BALL_ID = -1
FRAME_STORE_DIR = CACHE_ROOT / "frames"
FRAME_STORE_VERSION = 1


def kept_frames(frame_start: int, frame_end: int) -> np.ndarray:
    """Frames of [frame_start, frame_end) that the store keeps (even frame numbers)."""
    first = frame_start + (frame_start % STEP)
    return np.arange(first, frame_end, STEP)


def load_frame_store(match_id: int) -> pd.DataFrame:
    path = FRAME_STORE_DIR / f"{match_id}.v{FRAME_STORE_VERSION}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    frames, pl = load_tracking(match_id)
    frames = frames[frames["frame"] % STEP == 0]
    team_of = players(load_meta(match_id)).set_index("player_id")["team_id"]

    pl = pl[pl["frame"] % STEP == 0].merge(frames[["frame", "period", "time_s"]], on="frame")
    pl["team_id"] = pl["player_id"].map(team_of).astype(np.int32)
    pl["z"] = np.float32(np.nan)

    ball = frames.dropna(subset=["ball_x", "ball_y"])
    ball = pd.DataFrame({
        "frame": ball["frame"], "period": ball["period"], "time_s": ball["time_s"],
        "player_id": np.int32(BALL_ID), "team_id": np.int32(BALL_ID),
        "x": ball["ball_x"], "y": ball["ball_y"], "z": ball["ball_z"],
        "is_detected": ball["ball_detected"].fillna(False).astype(bool),
    })

    cols = ["frame", "period", "time_s", "player_id", "team_id", "x", "y", "z", "is_detected"]
    store = (pd.concat([pl[cols], ball[cols]], ignore_index=True)
             .sort_values(["frame", "team_id", "player_id"], ignore_index=True))
    FRAME_STORE_DIR.mkdir(parents=True, exist_ok=True)
    store.to_parquet(path, index=False)
    return store
