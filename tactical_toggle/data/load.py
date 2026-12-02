"""Loaders for SkillCorner match data. Each one fetches its files on demand first."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tactical_toggle.data.download import DATA_DIR, ensure_match

FPS = 10
CENTRE_BACKS = {"CB", "LCB", "RCB"}

# Derived data is cached under data/cache/ (git-ignored, rebuilt when missing).
CACHE_ROOT = DATA_DIR.parent / "cache"
# Parsed tracking is cached here; bump the version when the parsed format changes.
CACHE_DIR = CACHE_ROOT / "tracking"
TRACKING_CACHE_VERSION = 1


def load_meta(match_id: int) -> dict:
    """Raw `{id}_match.json` as a dict."""
    with open(ensure_match(match_id, ["match"])["match"]) as f:
        return json.load(f)


def teams(meta: dict) -> dict[int, str]:
    """Team id -> short name, home first."""
    return {meta[s]["id"]: meta[s]["short_name"] for s in ("home_team", "away_team")}


def starting_roles(meta: dict, team_id: int) -> list[str]:
    """Role acronyms of the team's starting outfield players."""
    return sorted(
        p["player_role"]["acronym"]
        for p in meta["players"]
        if p["team_id"] == team_id
        and p["start_time"] == "00:00:00"
        and p["player_role"]["acronym"] != "GK"
    )


def starting_formation(meta: dict, team_id: int) -> str:
    """'3-5-2', '3-4-3' or 'back four', from the starting lineup's roles."""
    roles = starting_roles(meta, team_id)
    if sum(r in CENTRE_BACKS for r in roles) != 3:
        return "back four"
    return "3-5-2" if roles.count("CF") == 2 else "3-4-3"


def players(meta: dict) -> pd.DataFrame:
    """One row per player in the match: id, team, number, name, role acronym."""
    return pd.DataFrame(
        {
            "player_id": p["id"],
            "team_id": p["team_id"],
            "number": p["number"],
            "name": p["short_name"],
            "role": p["player_role"]["acronym"],
            "starter": p["start_time"] == "00:00:00",
        }
        for p in meta["players"]
    )


def defends_left(meta: dict, team_id: int, period: int) -> bool:
    """True if the team defends the goal at negative x in this period.

    `home_team_side[period - 1]` is "left_to_right" when the home team attacks
    towards positive x, i.e. defends the left goal (checked: home keeper at x < 0).
    """
    home_left = meta["home_team_side"][period - 1] == "left_to_right"
    return home_left if team_id == meta["home_team"]["id"] else not home_left


def load_tracking(match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tracking as (frames, players) tables, parsed once and cached as Parquet.

    frames:  frame, period, time_s, ball_x, ball_y, ball_z, ball_detected,
             possession_group, possession_player_id   (frames without a period are dropped)
    players: frame, player_id, x, y, is_detected      (one row per player per frame)
    """
    stem = CACHE_DIR / f"{match_id}.v{TRACKING_CACHE_VERSION}"
    frames_path, players_path = stem.with_suffix(".frames.parquet"), stem.with_suffix(".players.parquet")
    if frames_path.exists() and players_path.exists():
        return pd.read_parquet(frames_path), pd.read_parquet(players_path)

    frame_rows, player_rows = [], []
    with open(ensure_match(match_id, ["tracking"])["tracking"]) as f:
        for line in f:
            d = json.loads(line)
            if d["period"] is None:
                continue
            ball, poss = d["ball_data"], d["possession"]
            frame_rows.append((
                d["frame"], d["period"], pd.Timedelta(d["timestamp"]).total_seconds(),
                ball["x"], ball["y"], ball["z"], ball["is_detected"],
                poss["group"], poss["player_id"],
            ))
            player_rows.extend(
                (d["frame"], p["player_id"], p["x"], p["y"], p["is_detected"])
                for p in d["player_data"]
            )

    frames = pd.DataFrame(frame_rows, columns=[
        "frame", "period", "time_s", "ball_x", "ball_y", "ball_z", "ball_detected",
        "possession_group", "possession_player_id"])
    frames = frames.astype({"frame": np.int32, "period": np.int8, "time_s": np.float32,
                            "ball_x": np.float32, "ball_y": np.float32, "ball_z": np.float32,
                            "possession_player_id": "Int32"})
    pl = pd.DataFrame(player_rows, columns=["frame", "player_id", "x", "y", "is_detected"])
    pl = pl.astype({"frame": np.int32, "player_id": np.int32, "x": np.float32,
                    "y": np.float32, "is_detected": bool})

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frames.to_parquet(frames_path, index=False)
    pl.to_parquet(players_path, index=False)
    return frames, pl


def load_phases(match_id: int) -> pd.DataFrame:
    """`{id}_phases_of_play.csv`, with `team_out_of_possession_id` added."""
    ph = pd.read_csv(ensure_match(match_id, ["phases"])["phases"])
    home, away = teams(load_meta(match_id))
    ph["team_out_of_possession_id"] = ph["team_in_possession_id"].map({home: away, away: home})
    return ph


def load_events(match_id: int) -> pd.DataFrame:
    """`{id}_dynamic_events.csv`."""
    return pd.read_csv(ensure_match(match_id, ["events"])["events"], low_memory=False)
