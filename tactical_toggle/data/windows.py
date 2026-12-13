"""Defending spells and the window catalogue.

Nothing here copies tracking data. The catalogue lists every possible training
window with an ID and metadata; a dataset later fetches the frames of a chosen
window from the frame store. Splits are made by filtering the catalogue, so
changing a split never re-extracts anything.

  team-match table  one row per (match, team): formation, pool, exclusion
  spell table       one row per defending spell: back-to-back phases of the
                    same opponent possession, merged (never across a period)
  window catalogue  one row per window: up to `window_s` of scored frames at
                    5 fps inside one spell, plus up to `context_s` of earlier
                    frames from the same spell as warm-up. Spells shorter than
                    the window give one shorter window (padded later).
                    Windows come only from continuously tracked frames: frames
                    without tracking (broadcast cuts, ~1.7% of spell frames) are
                    trimmed at a spell's start/end and split it into segments
                    in the middle; segments under `min_spell_s` are dropped

Pools (see PLAN.md section 4): D = dual-system team in a back three,
C = dual-system team in a back four, B = any other team in a match with a
dual-system team, A = the rest. A dual-system team has at least one usable
back-three and one back-four team-match.

  python -m tactical_toggle.data.windows [--window 10 --stride 1 --context 2]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from tactical_toggle.data.download import match_ids
from tactical_toggle.data.frames import STORE_FPS, kept_frames, load_frame_store
from tactical_toggle.data.load import (CACHE_ROOT, defends_left, load_meta, load_phases,
                                       starting_formation, teams)
from tactical_toggle.data.selection import is_excluded

WINDOWS_DIR = CACHE_ROOT / "windows"
CATALOGUE_VERSION = 3  # 2: windows only from continuously tracked segments; 3: Wellington 1899585 no longer excluded


# --------------------------------------------------------------------------- team-matches


def team_matches() -> pd.DataFrame:
    rows = []
    for mid in match_ids():
        meta = load_meta(mid)
        names = teams(meta)
        for team_id, name in names.items():
            opponent_id = next(t for t in names if t != team_id)
            formation = starting_formation(meta, team_id)
            rows.append({
                "match_id": mid, "team_id": team_id, "team": name,
                "opponent_id": opponent_id, "opponent": names[opponent_id],
                "formation": formation,
                "group": "back four" if formation == "back four" else "back three",
                "excluded": is_excluded(mid, team_id),
            })
    tm = pd.DataFrame(rows)

    usable = tm[~tm["excluded"]]
    groups = usable.groupby("team_id")["group"].agg(set)
    dual = set(groups[groups.apply(lambda g: g == {"back four", "back three"})].index)
    dual_matches = set(tm.loc[tm["team_id"].isin(dual), "match_id"])

    def pool(r):
        if r.excluded:
            return "excluded"
        if r.team_id in dual:
            return "D" if r.group == "back three" else "C"
        return "B" if r.match_id in dual_matches else "A"

    tm["dual_system"] = tm["team_id"].isin(dual)
    tm["pool"] = tm.apply(pool, axis=1)
    return tm


# --------------------------------------------------------------------------- spells


def spell_numbers(phases: pd.DataFrame) -> pd.Series:
    """Running spell number for phases sorted by match and frame_start: a new spell
    starts when the defending team or the period changes, or when there is a gap."""
    prev = phases.groupby("match_id")[["team_id", "period", "frame_end"]].shift()
    new = ((phases["team_id"] != prev["team_id"])
           | (phases["period"] != prev["period"])
           | (phases["frame_start"] != prev["frame_end"]))
    return new.cumsum()


def build_spells() -> pd.DataFrame:
    tm = team_matches().set_index(["match_id", "team_id"])
    rows = []
    for mid in match_ids():
        ph = load_phases(mid).assign(match_id=mid)
        rows.append(ph.rename(columns={"team_out_of_possession_id": "team_id",
                                       "team_out_of_possession_phase_type": "phase_type"})
                    [["match_id", "team_id", "period", "frame_start", "frame_end", "phase_type"]])
    ph = pd.concat(rows).sort_values(["match_id", "frame_start"], ignore_index=True)
    ph["spell"] = spell_numbers(ph)

    sp = ph.groupby("spell").agg(
        match_id=("match_id", "first"), team_id=("team_id", "first"), period=("period", "first"),
        frame_start=("frame_start", "first"), frame_end=("frame_end", "last"),
        n_phases=("phase_type", "size"), phase_types=("phase_type", " > ".join),
    ).reset_index(drop=True)
    sp["duration_s"] = (sp["frame_end"] - sp["frame_start"]) / 10
    sp["spell_no"] = sp.groupby(["match_id", "team_id"]).cumcount()
    sp["spell_id"] = (sp["match_id"].astype(str) + "_P" + sp["period"].astype(str) + "_"
                      + sp["team_id"].astype(str) + "_" + sp["spell_no"].map("{:03d}".format))
    sp = sp.join(tm[["team", "opponent_id", "opponent", "formation", "group", "pool"]],
                 on=["match_id", "team_id"])
    metas = {mid: load_meta(mid) for mid in sp["match_id"].unique()}
    sp["flip"] = [not defends_left(metas[m], t, p)
                  for m, t, p in zip(sp["match_id"], sp["team_id"], sp["period"])]
    cols = ["spell_id", "match_id", "period", "team_id", "team", "opponent_id", "opponent",
            "formation", "group", "pool", "flip", "frame_start", "frame_end", "duration_s",
            "n_phases", "phase_types"]
    return sp[cols]


# --------------------------------------------------------------------------- windows


def _frame_stats(match_id: int) -> pd.DataFrame:
    """Per kept frame and team: match minute, players present, share detected."""
    st = load_frame_store(match_id)
    st = st[st["team_id"] >= 0]
    g = st.groupby(["frame", "team_id"])
    out = g.agg(n_players=("player_id", "size"), detected=("is_detected", "mean"))
    out["minute"] = g["time_s"].first() / 60
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges of consecutive True values."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def build_windows(window_s: float = 10, stride_s: float = 1, context_s: float = 2,
                  min_spell_s: float = 1) -> pd.DataFrame:
    win, stride, ctx = (int(round(s * STORE_FPS)) for s in (window_s, stride_s, context_s))
    spells = build_spells()
    spells = spells[spells["duration_s"] >= min_spell_s]

    rows = []
    for mid, msp in spells.groupby("match_id"):
        stats = _frame_stats(mid)
        for sp in msp.itertuples():
            all_frames = kept_frames(sp.frame_start, sp.frame_end)
            own_all = stats.xs(sp.team_id, level="team_id").reindex(all_frames)
            opp_all = stats.xs(sp.opponent_id, level="team_id").reindex(all_frames)
            tracked = (own_all["n_players"].notna() & opp_all["n_players"].notna()).to_numpy()
            for g, (a, b) in enumerate(_runs(tracked)):
                if (b - a) < min_spell_s * STORE_FPS:
                    continue
                frames, own, opp = all_frames[a:b], own_all.iloc[a:b], opp_all.iloc[a:b]
                n = len(frames)
                starts = list(range(0, max(n - win, 0) + 1, stride))
                if n > win and starts[-1] != n - win:
                    starts.append(n - win)  # one more window so the segment's tail is covered
                for k, s in enumerate(starts):
                    e = min(s + win, n)
                    c = max(s - ctx, 0)
                    rows.append({
                        "window_id": f"{sp.spell_id}_g{g}_w{k:02d}",
                        "spell_id": sp.spell_id, "segment": g, "match_id": mid, "period": sp.period,
                        "team_id": sp.team_id, "opponent_id": sp.opponent_id,
                        "formation": sp.formation, "group": sp.group, "pool": sp.pool, "flip": sp.flip,
                        "context_first_frame": int(frames[c]), "first_frame": int(frames[s]),
                        "last_frame": int(frames[e - 1]),
                        "n_context": s - c, "n_frames": e - s, "padded": (e - s) < win,
                        "minute": float(own["minute"].iloc[s]),
                        "detected_share": float(own["detected"].iloc[s:e].mean()),
                        "min_players": int(own["n_players"].iloc[s:e].min()),
                        "min_opponents": int(opp["n_players"].iloc[s:e].min()),
                    })
    return pd.DataFrame(rows)


def catalogue_path(window_s=10, stride_s=1, context_s=2, min_spell_s=1):
    name = f"windows_w{window_s:g}s_s{stride_s:g}s_c{context_s:g}s_min{min_spell_s:g}s_{STORE_FPS}fps"
    return WINDOWS_DIR / f"{name}.v{CATALOGUE_VERSION}.parquet"


def load_windows(window_s=10, stride_s=1, context_s=2, min_spell_s=1) -> pd.DataFrame:
    """The window catalogue for these settings, built and cached on first use."""
    path = catalogue_path(window_s, stride_s, context_s, min_spell_s)
    if path.exists():
        return pd.read_parquet(path)
    cat = build_windows(window_s, stride_s, context_s, min_spell_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(path, index=False)
    return cat


def load_spells() -> pd.DataFrame:
    path = WINDOWS_DIR / f"spells.v{CATALOGUE_VERSION}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    sp = build_spells()
    path.parent.mkdir(parents=True, exist_ok=True)
    sp.to_parquet(path, index=False)
    return sp


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the spell table and window catalogue.")
    p.add_argument("--window", type=float, default=10)
    p.add_argument("--stride", type=float, default=1)
    p.add_argument("--context", type=float, default=2)
    p.add_argument("--min-spell", type=float, default=1)
    a = p.parse_args(argv)

    sp = load_spells()
    cat = load_windows(a.window, a.stride, a.context, a.min_spell)
    print(f"spells: {len(sp):,}  ->  {catalogue_path(a.window, a.stride, a.context, a.min_spell)}")
    summary = cat.groupby("pool").agg(
        team_matches=("team_id", lambda s: cat.loc[s.index, ["match_id", "team_id"]].drop_duplicates().shape[0]),
        spells=("spell_id", "nunique"), windows=("window_id", "size"),
        padded=("padded", "mean"), detected=("detected_share", "mean"),
        min_players=("min_players", "min"), min_opponents=("min_opponents", "min"),
    )
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
