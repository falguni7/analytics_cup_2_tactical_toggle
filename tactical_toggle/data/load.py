"""Loaders for SkillCorner match data. Each one fetches its files on demand first."""

from __future__ import annotations

import json

import pandas as pd

from tactical_toggle.data.download import ensure_match

FPS = 10
CENTRE_BACKS = {"CB", "LCB", "RCB"}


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


def load_phases(match_id: int) -> pd.DataFrame:
    """`{id}_phases_of_play.csv`, with `team_out_of_possession_id` added."""
    ph = pd.read_csv(ensure_match(match_id, ["phases"])["phases"])
    home, away = teams(load_meta(match_id))
    ph["team_out_of_possession_id"] = ph["team_in_possession_id"].map({home: away, away: home})
    return ph


def load_events(match_id: int) -> pd.DataFrame:
    """`{id}_dynamic_events.csv`."""
    return pd.read_csv(ensure_match(match_id, ["events"])["events"], low_memory=False)
