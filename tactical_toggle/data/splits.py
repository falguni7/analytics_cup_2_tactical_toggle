"""Training / validation / test splits as lists of window IDs (PLAN.md section 4).

Splits are made per team-match (whole matches where both sides are used), never
per window. They are rules applied to the window catalogue, so they can always
be rebuilt; the written ID lists are a convenience and a record, kept under the
git-ignored data/ folder.

  stage 1      forecaster, back four only:
               train = pool A (minus the validation matches) + pool B + pool C
                       (pool C = the dual-system teams' back four, test teams
                       included: the toggle always knows a team's back four;
                       only their back three, pool D, is held out)
               val   = both sides of the whole pool A matches in STAGE1_VAL_MATCHES
  stage 2 / 3  translator, one fold per test team:
               train = pools C (back-four input) and D (back-three targets) of the
                       dual-system teams that are neither the test team nor Macarthur
               val   = Macarthur (C and D), the same in every fold
               test  = the test team (C and D)
  joint        stage 1 on both systems (decided 2026-12-07), one fold per test
               team, whole matches:
               val   = JOINT_VAL_MATCH (Auckland back four v CC Mariners back
                       three 3-4-3; until 2026-12-13 Melbourne City v Macarthur
                       2006229, now in training), parts val_b4 / val_b3
               test  = the fold's back-three matches (both sides), test_b4 / test_b3
               train = every other match, both sides; back four / back three
                       per window from data/formations.py (team sheet plus the
                       changes listed in data/selection.py)

  python -m tactical_toggle.data.splits
"""

from __future__ import annotations

import json

import pandas as pd

from tactical_toggle.data.formations import system_of
from tactical_toggle.data.load import CACHE_ROOT
from tactical_toggle.data.windows import load_windows

SPLITS_DIR = CACHE_ROOT.parent / "splits"

STAGE1_VAL_MATCHES = (2007448, 2016236)   # Brisbane v Perth, Adelaide v Western United
STAGE2_VAL_TEAM = 1804                    # Macarthur FC
TEST_TEAMS = {870: "mariners", 867: "wellington", 869: "sydney"}

JOINT_VAL_MATCH = 2007721                 # Auckland (back four) v CC Mariners (back three, 3-4-3)
JOINT_VAL_B3_TEAM = 870                   # CC Mariners: the validation match's back-three side
JOINT_TEST_MATCHES = {"sydney": (2013725,), "mariners": (1953632, 2010085),     # mariners: 2007721 is validation
                      "wellington": (1927964,)}


def stage1_split(cat: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    cat = load_windows() if cat is None else cat
    val = cat["match_id"].isin(STAGE1_VAL_MATCHES)
    assert set(cat.loc[val, "pool"]) == {"A"}, "stage 1 validation matches must be pool A"
    train = cat["pool"].isin(["A", "B", "C"]) & ~val
    return {"train": cat[train], "val": cat[val]}


def stage2_fold(test_team: int, cat: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Windows for one leave-one-team-out fold, keyed '<part>_<pool>' (e.g. 'train_C')."""
    if test_team not in TEST_TEAMS:
        raise ValueError(f"test team must be one of {sorted(TEST_TEAMS)}")
    cat = load_windows() if cat is None else cat
    dual = cat[cat["pool"].isin(["C", "D"])]
    train_teams = set(dual["team_id"]) - {test_team, STAGE2_VAL_TEAM}
    parts = {"train": dual["team_id"].isin(train_teams),
             "val": dual["team_id"] == STAGE2_VAL_TEAM,
             "test": dual["team_id"] == test_team}
    return {f"{part}_{pool}": dual[mask & (dual["pool"] == pool)]
            for part, mask in parts.items() for pool in ("C", "D")}


def joint_split(fold: str, cat: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Joint back four + back three split for one fold ('sydney', ...)."""
    cat = load_windows() if cat is None else cat
    cat = cat[cat["pool"] != "excluded"]
    test = cat["match_id"].isin(JOINT_TEST_MATCHES[fold])
    val = cat["match_id"] == JOINT_VAL_MATCH
    b3 = system_of(cat) == 1
    assert not (test & val).any()
    assert set(cat.loc[val & b3, "team_id"]) == {JOINT_VAL_B3_TEAM}, "unexpected validation back-three team"
    return {"train": cat[~test & ~val],
            "val_b4": cat[val & ~b3], "val_b3": cat[val & b3],
            "test_b4": cat[test & ~b3], "test_b3": cat[test & b3]}


def all_splits(cat: pd.DataFrame | None = None) -> dict[str, dict[str, pd.DataFrame]]:
    cat = load_windows() if cat is None else cat
    out = {"stage1": stage1_split(cat)}
    for team, name in TEST_TEAMS.items():
        out[f"stage2_{name}"] = stage2_fold(team, cat)
    for fold in JOINT_TEST_MATCHES:
        out[f"joint_{fold}"] = joint_split(fold, cat)
    return out


def write_splits() -> dict[str, dict[str, pd.DataFrame]]:
    """Write every split as JSON lists of window IDs under data/splits/."""
    splits = all_splits()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name, parts in splits.items():
        with open(SPLITS_DIR / f"{name}.json", "w") as f:
            json.dump({k: v["window_id"].tolist() for k, v in parts.items()}, f)
    return splits


def load_split(name: str) -> dict[str, list[str]]:
    """Window ID lists of one split ('stage1', 'stage2_mariners', 'joint_sydney', ...), written if missing."""
    path = SPLITS_DIR / f"{name}.json"
    if not path.exists():
        write_splits()
    with open(path) as f:
        return json.load(f)


def summary(splits: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for name, parts in splits.items():
        for part, w in parts.items():
            tm = w[["match_id", "team_id"]].drop_duplicates()
            rows.append({"split": name, "part": part, "team_matches": len(tm),
                         "teams": w["team_id"].nunique(), "windows": len(w),
                         "spells": w["spell_id"].nunique(),
                         "matches": " ".join(map(str, sorted(tm["match_id"])))})
    return pd.DataFrame(rows)


def main():
    splits = write_splits()
    print(f"written to {SPLITS_DIR}")
    print(summary(splits).to_string(index=False))


if __name__ == "__main__":
    main()
