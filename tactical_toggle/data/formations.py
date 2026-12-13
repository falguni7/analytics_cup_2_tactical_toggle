"""Named formation and system (back four / back three) of every window, from the team sheet plus listed changes.

The named formation of a team-match is read from the starting roles of match.json (`sheet_formation`).
Known changes during a match, or sheets that do not describe how a team defended, are listed in
data/selection.py FORMATION_CHANGES and override the sheet from a match minute on.

  formation_of(windows)   named formation per window ("4-4-2", "3-4-3", ...); needs match_id, team_id, minute
  system_of(windows)      1.0 = back three, 0.0 = back four
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from tactical_toggle.data.load import load_meta, starting_roles
from tactical_toggle.data.selection import FORMATION_CHANGES

DEFENDERS = {"LB", "RB", "LCB", "CB", "RCB", "LWB", "RWB"}
CENTRE_BACKS = {"LCB", "CB", "RCB"}
HOLDING = {"DM", "LDM", "RDM"}
MIDFIELD = {"LM", "RM", "LCM", "CM", "RCM"}
ATTACKING_MID = {"AM", "CAM", "LAM", "RAM"}
WIDE_FORWARDS = {"LW", "RW", "LF", "RF"}
STRIKERS = {"CF", "ST"}


def sheet_formation(roles: list[str]) -> str:
    """Named formation from the starting roles (goalkeeper ignored)."""
    n = lambda s: sum(r in s for r in roles)
    if n(CENTRE_BACKS) == 3:
        return "3-5-2" if n(STRIKERS) == 2 else "3-4-3"
    d, dm, mid, am, wf, cf = n(DEFENDERS), n(HOLDING), n(MIDFIELD), n(ATTACKING_MID), n(WIDE_FORWARDS), n(STRIKERS)
    if dm == 2 and am == 1 and wf == 2 and cf == 1:
        return "4-2-3-1"
    if cf == 2 and mid == 2 and wf == 2 and dm == 0 and am == 0:
        return "4-4-2"
    if dm == 1 and mid == 2 and wf == 2 and cf == 1:
        return "4-3-3"
    if dm == 1 and mid == 2 and am == 2 and cf == 1:
        return "4-3-2-1"
    return "-".join(str(x) for x in (d, dm, mid, am + wf, cf) if x)


def is_back_three(formation: str) -> bool:
    return formation.startswith("3-")


@lru_cache(maxsize=None)
def team_match_formation(match_id: int, team_id: int) -> str:
    """The sheet's named formation of a team-match (before any listed change)."""
    return sheet_formation(starting_roles(load_meta(int(match_id)), int(team_id)))


def formation_of(windows: pd.DataFrame) -> np.ndarray:
    """Named formation per window: the sheet's, or a FORMATION_CHANGES entry from its minute on."""
    out = np.array([team_match_formation(m, t) for m, t in zip(windows["match_id"], windows["team_id"])], dtype=object)
    for (mid, tid), changes in FORMATION_CHANGES.items():
        here = ((windows["match_id"] == mid) & (windows["team_id"] == tid)).to_numpy()
        if not here.any():
            continue
        minute = windows["minute"].to_numpy()
        for start, formation, _ in sorted(changes):
            out[here & ((minute >= start) | (start <= 0))] = formation
    return out


def system_of(windows: pd.DataFrame) -> np.ndarray:
    """System token per window: 1 = back three, 0 = back four."""
    return np.array([is_back_three(f) for f in formation_of(windows)], np.float32)
