"""Do teams differ in how they defend? (PLAN.md section 3, style features)

Before hand-made style features are given to the forecaster, check which of
them are a property of the *team*: stable from match to match of one team and
different between teams. Only those can work as a style.

Data: the back-four team-matches that stage 1 and stage 2 validation may use
(pools A and B, plus Macarthur's back four). The three test teams and all
back-three matches are left out, so no choice made here sees test data.

Frames: the team's defending phases (phases of play), at 5 fps, rotated so the
team defends the left goal, split into phase groups:
  high block, medium block, low block, transition (defending_transition,
  defending_quick_break, defending_direct), chaotic. Set plays are left out.

Features (outfield players only; formation-neutral, so a back three can be
measured the same way):
  shape      last-line height (deepest outfield player, m from our goal line),
             team length, team width, compactness (mean distance to the
             outfield centre), ball gap (ball x minus last-line x)
  pressing   distance from the ball to our nearest player, players within
             10 m of the ball, closing speed of the nearest player when the
             ball is within 15 m (m/s over the next 1 s)
  reaction   step-up gain: last-line movement per metre of ball movement in x
             (ball over [t, t+1 s], line 0.4 s later); shift gain: the same
             for the outfield centre's y against the ball's y
  recovery   over the first 3 s of a phase: change of compactness per second,
             speed back towards our goal of the players ahead of the ball

Test, per phase group and feature, on one value per team-match (at least
MIN_SECONDS of that group):
  eta2      share of the variance explained by the team (one-way ANOVA)
  p         permutation p-value: team labels shuffled over team-matches
  q         Benjamini-Hochberg over all group x feature tests
  sd_team   spread of the team means; sd_within: spread within a team
  r_halves  correlation of first-half and second-half values over
            team-matches (stability within a match)

Outputs in reports/style_consistency/: per team-match values and the test table.

  python -m prechecks.style_consistency
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from tactical_toggle.data.download import PROJECT_ROOT
from tactical_toggle.data.frames import BALL_ID, STORE_FPS, load_frame_store
from tactical_toggle.data.load import defends_left, load_meta, load_phases, players
from tactical_toggle.data.splits import STAGE2_VAL_TEAM
from tactical_toggle.data.windows import team_matches

OUT_DIR = PROJECT_ROOT / "reports" / "style_consistency"
GROUPS = {"high_block": "high block", "medium_block": "medium block", "low_block": "low block",
          "defending_transition": "transition", "defending_quick_break": "transition",
          "defending_direct": "transition", "chaotic": "chaotic"}
GROUP_ORDER = ["high block", "medium block", "low block", "transition", "chaotic"]
MIN_SECONDS = 60
LAG, SPAN, PRESS_R, NEAR_R, REC = 2, STORE_FPS, 15.0, 10.0, 3 * STORE_FPS  # frames / m
MEANS = ["last-line height", "team length", "team width", "compactness", "ball gap",
         "nearest to ball", "players within 10 m", "closing speed"]
GAINS = ["step-up gain", "shift gain"]
RECOVERY = ["compactness change", "recovery speed"]
FEATURES = MEANS + GAINS + RECOVERY


def scope() -> pd.DataFrame:
    tm = team_matches()
    keep = tm["pool"].isin(["A", "B"]) | ((tm["pool"] == "C") & (tm["team_id"] == STAGE2_VAL_TEAM))
    return tm[keep]


def team_arrays(store: pd.DataFrame, meta: dict, team_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frames, outfield positions [F, 10, 2] (NaN where missing) and ball [F, 2],
    raw coordinates, over all frames of the store."""
    roster = players(meta)
    outfield = set(roster.loc[(roster.team_id == team_id) & (roster.role != "GK"), "player_id"])
    frames = np.sort(store["frame"].unique())
    fi = {f: i for i, f in enumerate(frames)}
    pl = store[store["player_id"].isin(outfield)].copy()
    pl["slot"] = pl.groupby("frame").cumcount()
    pl = pl[pl["slot"] < 10]
    pos = np.full((len(frames), 10, 2), np.nan, np.float32)
    pos[pl["frame"].map(fi).to_numpy(), pl["slot"].to_numpy()] = pl[["x", "y"]].to_numpy()
    ball = np.full((len(frames), 2), np.nan, np.float32)
    b = store[store["player_id"] == BALL_ID]
    ball[b["frame"].map(fi).to_numpy()] = b[["x", "y"]].to_numpy()
    return frames, pos, ball


class Acc:
    """Per (period, group) sums for one team-match."""

    def __init__(self):
        self.n = 0
        self.sums = dict.fromkeys(MEANS, 0.0)
        self.counts = dict.fromkeys(MEANS, 0)
        self.gain = {g: [0.0, 0.0] for g in GAINS}       # sum(dball * dline), sum(dball^2)
        self.rec = {r: [] for r in RECOVERY}

    def add_mean(self, name, values):
        v = values[np.isfinite(values)]
        self.sums[name] += float(v.sum())
        self.counts[name] += len(v)

    def values(self) -> dict:
        out = {m: self.sums[m] / self.counts[m] if self.counts[m] else np.nan for m in MEANS}
        out.update({g: xy / xx if xx > 0 else np.nan for g, (xy, xx) in self.gain.items()})
        out.update({r: float(np.mean(v)) if v else np.nan for r, v in self.rec.items()})
        return out


def phase_features(acc: Acc, pos: np.ndarray, ball: np.ndarray, half_length: float) -> None:
    """pos [T, 10, 2], ball [T, 2] of one phase, rotated (we defend the left goal)."""
    T = len(pos)
    ok = (np.isfinite(pos[..., 0]).sum(1) >= 9) & np.isfinite(ball).all(1)
    x, y = pos[..., 0], pos[..., 1]
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        last = np.nanmin(x, 1)
        centre = np.nanmean(pos, 1)
        compact = np.nanmean(np.linalg.norm(pos - centre[:, None], axis=-1), 1)
        dist = np.linalg.norm(pos - ball[:, None], axis=-1)
        near = np.nanmin(dist, 1)
        length = np.nanmax(x, 1) - last
        width = np.nanmax(y, 1) - np.nanmin(y, 1)
    for a in (last, centre[:, 1], compact, near, length, width):
        a[~ok] = np.nan
    acc.n += int(ok.sum())
    acc.add_mean("last-line height", last + half_length)
    acc.add_mean("team length", length)
    acc.add_mean("team width", width)
    acc.add_mean("compactness", compact)
    acc.add_mean("ball gap", ball[:, 0] - last)
    acc.add_mean("nearest to ball", near)
    acc.add_mean("players within 10 m", np.where(ok, (dist < NEAR_R).sum(1), np.nan).astype(float))

    if T > SPAN + LAG:
        t = np.arange(T - SPAN - LAG)
        j = np.nanargmin(np.where(np.isfinite(dist), dist, np.inf), 1)
        d0 = dist[t, j[t]]
        d1 = dist[t + SPAN, j[t]]
        close = (d0 - d1) / (SPAN / STORE_FPS)
        acc.add_mean("closing speed", np.where(d0 < PRESS_R, close, np.nan))
        for gain, line, axis in (("step-up gain", last, 0), ("shift gain", centre[:, 1], 1)):
            db = ball[t + SPAN, axis] - ball[t, axis]
            dl = line[t + SPAN + LAG] - line[t + LAG]
            m = np.isfinite(db) & np.isfinite(dl)
            acc.gain[gain][0] += float((db[m] * dl[m]).sum())
            acc.gain[gain][1] += float((db[m] ** 2).sum())

    if T > REC and ok[0] and ok[REC]:
        acc.rec["compactness change"].append(float((compact[REC] - compact[0]) / 3))
        ahead = np.isfinite(x[0]) & np.isfinite(x[REC]) & (x[0] > ball[0, 0])
        if ahead.any():
            acc.rec["recovery speed"].append(float((x[0, ahead] - x[REC, ahead]).mean() / 3))


def match_features(match_id: int, team_ids: list[int]) -> list[dict]:
    meta = load_meta(match_id)
    store = load_frame_store(match_id)
    ph = load_phases(match_id)
    half_length = meta["pitch_length"] / 2
    rows = []
    for team_id in team_ids:
        frames, pos, ball = team_arrays(store, meta, team_id)
        accs: dict[tuple, Acc] = {}
        own = ph[(ph.team_out_of_possession_id == team_id)
                 & ph.team_out_of_possession_phase_type.isin(GROUPS)]
        for r in own.itertuples():
            lo, hi = np.searchsorted(frames, [r.frame_start, r.frame_end])
            if hi - lo < 2:
                continue
            p, b = pos[lo:hi].copy(), ball[lo:hi].copy()
            if not defends_left(meta, team_id, r.period):
                p, b = -p, -b
            key = (r.period, GROUPS[r.team_out_of_possession_phase_type])
            phase_features(accs.setdefault(key, Acc()), p, b, half_length)
        for (period, group), acc in accs.items():
            rows.append({"match_id": match_id, "team_id": team_id, "period": period, "group": group,
                         "seconds": acc.n / STORE_FPS, **acc.values(), "_acc": acc})
    return rows


def combine(rows: pd.DataFrame) -> pd.DataFrame:
    """Merge the two halves of each team-match into one value per feature."""
    out = []
    for (mid, team, group), g in rows.groupby(["match_id", "team_id", "group"]):
        acc = Acc()
        for a in g["_acc"]:
            acc.n += a.n
            for m in MEANS:
                acc.sums[m] += a.sums[m]
                acc.counts[m] += a.counts[m]
            for k in GAINS:
                acc.gain[k][0] += a.gain[k][0]
                acc.gain[k][1] += a.gain[k][1]
            for k in RECOVERY:
                acc.rec[k] += a.rec[k]
        out.append({"match_id": mid, "team_id": team, "group": group, "seconds": acc.n / STORE_FPS,
                    **acc.values()})
    return pd.DataFrame(out)


def eta2(v: np.ndarray, lab: np.ndarray) -> float:
    grand = v.mean()
    between = sum(len(v[lab == t]) * (v[lab == t].mean() - grand) ** 2 for t in np.unique(lab))
    total = ((v - grand) ** 2).sum()
    return between / total if total > 0 else np.nan


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    ps = p[ok]
    order = np.argsort(ps)
    ranked = ps[order] * len(ps) / np.arange(1, len(ps) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    tmp = np.empty_like(ps)
    tmp[order] = ranked
    q[ok] = tmp
    return q


def test(tm_vals: pd.DataFrame, halves: pd.DataFrame, perms: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for group in GROUP_ORDER:
        g = tm_vals[(tm_vals.group == group) & (tm_vals.seconds >= MIN_SECONDS)]
        h = halves[(halves.group == group) & (halves.seconds >= MIN_SECONDS / 2)]
        hw = h.pivot_table(index=["match_id", "team_id"], columns="period", values=FEATURES)
        for f in FEATURES:
            d = g[["team_id", f]].dropna()
            counts = d.team_id.value_counts()
            d = d[d.team_id.isin(counts[counts >= 2].index)]   # teams with >= 2 matches
            row = {"group": group, "feature": f, "team-matches": len(d), "teams": d.team_id.nunique()}
            if row["teams"] >= 3:
                v, lab = d[f].to_numpy(), d.team_id.to_numpy()
                e = eta2(v, lab)
                null = np.array([eta2(v, rng.permutation(lab)) for _ in range(perms)])
                means = d.groupby("team_id")[f].mean()
                row.update({"eta2": e, "p": (1 + (null >= e).sum()) / (1 + perms),
                            "eta2 by chance": null.mean(),
                            "sd_team": means.std(),
                            "sd_within": np.sqrt(d.groupby("team_id")[f].var().mean())})
            if (f, 1) in hw and (f, 2) in hw:
                pair = hw[[(f, 1), (f, 2)]].dropna()
                if len(pair) >= 5:
                    row["r_halves"] = pair.corr().iloc[0, 1]
            rows.append(row)
    out = pd.DataFrame(rows)
    out["q"] = bh(out.get("p", pd.Series(np.nan, index=out.index)).to_numpy())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--perms", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc = scope()
    rows = []
    for mid, g in sc.groupby("match_id"):
        rows += match_features(mid, g.team_id.tolist())
        print(f"match {mid}: {len(g)} team(s)", flush=True)
    halves = pd.DataFrame(rows)
    tm_vals = combine(halves).merge(sc[["match_id", "team_id", "team"]], on=["match_id", "team_id"])
    tm_vals.to_csv(OUT_DIR / "team_match_values.csv", index=False)
    halves.drop(columns="_acc").to_csv(OUT_DIR / "half_values.csv", index=False)

    res = test(tm_vals, halves.drop(columns="_acc"), a.perms, a.seed)
    res.to_csv(OUT_DIR / "consistency.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n{len(sc)} team-matches, {sc.team_id.nunique()} teams; "
          f"test uses teams with >= 2 team-matches of >= {MIN_SECONDS} s in the group\n")
    print(res.round(3).to_string(index=False))
    print("\nSeconds per team-match and group (median):")
    print(tm_vals.groupby("group").seconds.median().reindex(GROUP_ORDER).round(0).to_string())


if __name__ == "__main__":
    main()
