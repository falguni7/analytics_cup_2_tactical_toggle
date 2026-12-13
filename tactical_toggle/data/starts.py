"""Defending spell starts: the samples of the stage 2 start model (PLAN.md section 3).

A start is the first tracked frame of one of our defending spells: the frame
the stage 1 rollout of that spell begins from. Every start gets a type, read
from the dynamic events:

  restart   the ball was dead before the opponent restarted: either the
            opponent's first possession in the spell has a restart "for" them
            in `game_interruption_before`, or the last possession (either
            team) before the spell start ended with a restart for the
            opponent in `game_interruption_after` (our "..._against", their
            "..._for"). Types: throw-in, goal kick, free kick, corner,
            kick-off (after a goal), penalty.
  open play otherwise, if our possession ended (no interruption after it)
            shortly before the spell: how we lost the ball (pass, possession
            loss, clearance, shot, other). `loss_gap_s` = seconds from the end
            of that possession to the spell start.
  unclear   anything else (e.g. the opponent kept the ball across a gap in
            the phases), with the raw labels kept for a look.

Anchor (decided 2026-12-07, user): the frame whose shape stage 2 predicts and
stage 1 rolls out from.
  restart   the frame the opponent takes it: `frame_start` of the opponent's
            possession in the spell that carries the restart label
            (`throw_in_for`, ...). The phase often starts earlier, while the
            ball is still being fetched (a goal kick: 8 s in one case).
  open play the frame the opponent has won the ball and is about to play:
            `frame_start` of the opponent's first possession in the spell.
Both are looked up only inside the spell, rounded up to the 5 fps store grid
(even frames). `anchor_ok`: an anchor was found and lies in a tracked segment
of the spell with at least `MIN_AFTER_S` of tracking after it. `anchor_lag_s`
= anchor - spell start. `trim_s` = first tracked frame - spell start.

`loss_frame`: end of our last possession (open play only); the loss location
is taken from the ball tracking there (event coordinates are flipped by
attacking direction, so they are not used).

`phase_at_anchor` / `category` (reporting only, never a model input; PLAN.md):
SkillCorner's out-of-possession phase at the anchor, grouped as organized
(high / medium / low block), transition (transition / quick break / direct),
chaotic, set piece (defending set play).

  python -m tactical_toggle.data.starts      (counts per type, system, joint split part)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tactical_toggle.data.formations import system_of
from tactical_toggle.data.frames import load_frame_store
from tactical_toggle.data.load import load_events, load_phases
from tactical_toggle.data.splits import JOINT_TEST_MATCHES, JOINT_VAL_MATCH
from tactical_toggle.data.windows import WINDOWS_DIR, load_spells, load_windows

STARTS_VERSION = 2  # 2: match minute at the anchor; system from data/formations.py

FPS = 10                      # event / phase frame numbers
OPP_LOOKAHEAD_S = 10          # the opponent's first possession must begin this soon after the spell start
LOSS_LOOKBACK_S = 5           # our last possession must end this soon before the spell start
MIN_AFTER_S = 1               # tracked seconds needed after the anchor

_KIND = {"throw_in": "throw-in", "goal_kick": "goal kick", "free_kick": "free kick", "corner": "corner",
         "penalty": "penalty"}
# restart for the opponent, as the label reads on the opponent's events / on ours
OPP_RESTART = {**{f"{k}_for": v for k, v in _KIND.items()}, "goal_against": "kick-off"}
OUR_RESTART = {**{f"{k}_against": v for k, v in _KIND.items()}, "goal_for": "kick-off"}
LOSSES = {"pass": "pass", "possession_loss": "possession loss", "clearance": "clearance", "shot": "shot"}
CATEGORY = {"high_block": "organized", "medium_block": "organized", "low_block": "organized",
            "defending_transition": "transition", "defending_quick_break": "transition",
            "defending_direct": "transition", "chaotic": "chaotic", "defending_set_play": "set piece"}


def _match_starts(match_id: int, spells: pd.DataFrame) -> list[dict]:
    ev = load_events(match_id)
    pp = ev[ev["event_type"] == "player_possession"].sort_values("frame_start")
    ph = load_phases(match_id)
    rows = []
    for sp in spells.itertuples():
        opp = pp[(pp["team_id"] == sp.opponent_id) & (pp["frame_start"] >= sp.frame_start - FPS)
                 & (pp["frame_start"] <= min(sp.frame_end, sp.frame_start + OPP_LOOKAHEAD_S * FPS))]
        before = opp["game_interruption_before"].iloc[0] if len(opp) else np.nan
        prev = pp[pp["frame_end"] <= sp.frame_start + FPS]
        prev = prev.iloc[-1] if len(prev) else None
        after = prev["game_interruption_after"] if prev is not None else np.nan
        prev_ours = prev is not None and prev["team_id"] == sp.team_id
        row = {"spell_id": sp.spell_id, "restart_raw": before, "prev_after_raw": after,
               "prev_ours": prev_ours, "loss_raw": np.nan, "loss_gap_s": np.nan, "loss_frame": np.nan}
        restart = OPP_RESTART.get(before) or ((OUR_RESTART if prev_ours else OPP_RESTART).get(after)
                                              if isinstance(after, str) else None)
        in_spell = pp[(pp["team_id"] == sp.opponent_id) & (pp["frame_start"] >= sp.frame_start - FPS)
                      & (pp["frame_start"] < sp.frame_end)]
        if restart:
            row["start_type"] = restart
            taker = in_spell[in_spell["game_interruption_before"].isin(list(OPP_RESTART))]
            row["anchor_event"] = taker["frame_start"].iloc[0] if len(taker) else np.nan
        else:
            row["anchor_event"] = in_spell["frame_start"].iloc[0] if len(in_spell) else np.nan
            ours = pp[(pp["team_id"] == sp.team_id) & (pp["frame_end"] <= sp.frame_start + FPS)
                      & (pp["frame_end"] >= sp.frame_start - LOSS_LOOKBACK_S * FPS)]
            ours = ours[ours["game_interruption_after"].isna()]
            if len(ours):
                last = ours.iloc[-1]
                row.update(loss_raw=last["end_type"], loss_gap_s=(sp.frame_start - last["frame_end"]) / FPS,
                           loss_frame=last["frame_end"])
                row["start_type"] = "open play: " + LOSSES.get(last["end_type"], "other")
            else:
                row["start_type"] = "unclear"
        a = row["anchor_event"]
        hit = ph[(ph["frame_start"] <= a) & (ph["frame_end"] > a)] if a == a else ph.iloc[:0]
        row["phase_at_anchor"] = hit["team_out_of_possession_phase_type"].iloc[0] if len(hit) else None
        row["category"] = CATEGORY.get(row["phase_at_anchor"])
        rows.append(row)
    return rows


def build_starts() -> pd.DataFrame:
    """One row per defending spell with a window: type, anchor frame, gaps, joint split part."""
    spells = load_spells()
    win = load_windows()
    first = win.groupby("spell_id")["first_frame"].min().rename("first_tracked")
    segs = (win.groupby(["spell_id", "segment"])
            .agg(seg_start=("first_frame", "min"), seg_end=("last_frame", "max")).reset_index())
    spells = spells[spells["spell_id"].isin(first.index)]
    rows = []
    for mid, msp in spells.groupby("match_id"):
        rows += _match_starts(mid, msp)
    st = spells.merge(pd.DataFrame(rows), on="spell_id").join(first, on="spell_id")
    st["trim_s"] = (st["first_tracked"] - st["frame_start"]) / FPS
    a = st["anchor_event"]
    st["anchor_frame"] = a + (a % 2)                       # 5 fps store grid
    st["anchor_lag_s"] = (st["anchor_frame"] - st["frame_start"]) / FPS
    m = st[["spell_id", "anchor_frame"]].dropna().merge(segs, on="spell_id")
    m = m[(m["anchor_frame"] >= m["seg_start"]) & (m["anchor_frame"] <= m["seg_end"])]
    m["after_s"] = (m["seg_end"] - m["anchor_frame"]) / FPS
    st = st.merge(m[["spell_id", "segment", "after_s"]], on="spell_id", how="left")
    st["anchor_ok"] = st["after_s"] >= MIN_AFTER_S
    st["minute"] = np.nan
    for mid, idx in st.groupby("match_id").groups.items():
        times = load_frame_store(mid).groupby("frame")["time_s"].first()
        ref = st.loc[idx, "anchor_frame"].fillna(st.loc[idx, "frame_start"])
        st.loc[idx, "minute"] = times.reindex(ref.to_numpy(), method="nearest").to_numpy() / 60
    st["system"] = np.where(system_of(st) == 1, "back three", "back four")
    st["set"] = ~st["start_type"].str.startswith(("open play", "unclear"))
    return st


def load_starts(rebuild: bool = False) -> pd.DataFrame:
    """`build_starts()`, cached under the git-ignored data folder."""
    path = WINDOWS_DIR / f"starts.v{STARTS_VERSION}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    st = build_starts()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.to_parquet(path, index=False)
    return st


def joint_part(st: pd.DataFrame, fold: str = "sydney") -> pd.Series:
    part = pd.Series("train", index=st.index)
    part[st["match_id"] == JOINT_VAL_MATCH] = "val"
    part[st["match_id"].isin(JOINT_TEST_MATCHES[fold])] = "test"
    part[st["pool"] == "excluded"] = "excluded"
    return part


def main():
    pd.set_option("display.width", 220)
    st = load_starts(rebuild=True)
    st["part"] = joint_part(st)
    print(f"{len(st):,} defending spells with a window")
    print("\nstart type x system (all used team-matches):")
    used = st[st["part"] != "excluded"]
    print(pd.crosstab(used["start_type"], used["system"], margins=True).to_string())
    print("\nstart type x joint_sydney part / system:")
    print(pd.crosstab(used["start_type"], [used["part"], used["system"]]).to_string())
    print("\nanchor found / in tracking with >= 1 s after it, by type and system:")
    used = used.assign(found=used["anchor_frame"].notna(), tracked=used["after_s"].notna())
    print(used.groupby(["start_type", "system"])[["found", "tracked", "anchor_ok"]].sum().unstack().to_string())
    ok = used[used["anchor_ok"]]
    print(f"\nusable starts: {len(ok):,} of {len(used):,}")
    print(pd.crosstab(ok["start_type"].where(~ok["start_type"].str.startswith("open play"), "open play"),
                      [ok["part"], ok["system"]], margins=True).to_string())
    print("\nanchor_lag_s (spell start -> anchor) by type, usable starts:")
    print(ok.groupby("start_type")["anchor_lag_s"].quantile([.1, .5, .9]).unstack().round(1).to_string())
    print("\ntrim_s (spell start -> first tracked frame) quantiles by set / open play:")
    print(used.groupby("set")["trim_s"].quantile([0.5, 0.75, 0.9, 0.95, 0.99]).unstack().round(2).to_string())
    for cut in (0.5, 1, 2):
        print(f"  share with trim_s > {cut} s:", used.groupby("set")["trim_s"].apply(lambda x: (x > cut).mean()).round(3).to_dict())
    print("\nloss_gap_s (our last possession end -> spell start), open play:")
    print(used.groupby("start_type")["loss_gap_s"].describe(percentiles=[.5, .9, .99]).dropna().round(2).to_string())
    print("\nraw interruption labels:", used["restart_raw"].value_counts().to_dict())
    print("raw loss end types:", used["loss_raw"].value_counts().to_dict())
    u = used[used["start_type"] == "unclear"]
    print(f"\nunclear ({len(u)}): previous possession ours {u['prev_ours'].mean():.2f}; "
          f"its interruption after: {u['prev_after_raw'].value_counts(dropna=False).head(8).to_dict()}; "
          f"first phase: {u['phase_types'].str.split(' > ').str[0].value_counts().head(6).to_dict()}")
    print("first-window frames (5 fps) by set:", used.groupby("set")["first_window_frames"].describe().round(1).to_dict())


if __name__ == "__main__":
    main()
