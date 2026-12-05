"""Hand-made style features of a defending team (PLAN.md section 3, style).

The same 6 features in each of the three block phases (high, medium, low block;
phases of play), on outfield players at 5 fps, rotated so the team defends the
left goal. Chosen by prechecks/style_consistency.py (team effect in the blocks,
none in transition or chaotic):

  last-line height  deepest outfield player, m from our goal line
  ball gap          ball x minus last-line x
  nearest to ball   distance from the ball to our nearest outfield player
  compactness       mean distance of outfield players to their centre
  step-up gain      last-line movement per metre of ball movement in x
                    (ball over [t, t + 1 s], line 0.4 s later; pooled slope)
  shift gain        the same for the outfield centre's y against the ball's y

Style vector of a target (team, match, half), 21 numbers:
  [high: 6 features, medium: 6, low: 6, missing flag per block: 3]
  A block with fewer than MIN_SECONDS (a whole match or more) or
  MIN_SECONDS / 2 (one half) of frames is missing: its values are set to 0
  (the training mean after scaling) and its flag to 1. Features are z-scored
  with the mean and SD of the training vectors (`Scaler`).

Two kinds of source, never the window's own match and half:
  one match   (`candidates`) one other match of the team in the source set,
              or the other half of the same match if it has no other match.
              This is what the toggle has: one back-four match of a team.
              Training draws one candidate per window and epoch.
  all matches (`vectors`) all of the team's other matches pooled.

Per (team, match, half, block) sums are cached in data/cache/style_features/.

  bank = candidates(target_windows, source_windows)   # one-match sources
  scaler = Scaler.fit(raw_u, miss_u)   # each distinct one-match vector once
  raw, missing, keys = vectors(target_windows, source_windows)   # all matches
  x = scaler(raw, missing)                                       # [n, 21]
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from tactical_toggle.data.frames import BALL_ID, STORE_FPS, load_frame_store
from tactical_toggle.data.load import CACHE_ROOT, defends_left, load_meta, load_phases, players

BLOCKS = ["high_block", "medium_block", "low_block"]
FEATURES = ["last-line height", "ball gap", "nearest to ball", "compactness", "step-up gain", "shift gain"]
MEANS = FEATURES[:4]
GAINS = FEATURES[4:]
N_STYLE = len(BLOCKS) * len(FEATURES) + len(BLOCKS)     # 21
MIN_SECONDS = 60
LAG, SPAN = 2, STORE_FPS                                 # frames: 0.4 s, 1 s
CACHE = CACHE_ROOT / "style_features"
VERSION = 1
SUMS = ["frames", *[f"s:{m}" for m in MEANS], *[f"xy:{g}" for g in GAINS], *[f"xx:{g}" for g in GAINS]]


def _team_arrays(store: pd.DataFrame, meta: dict, team_id: int):
    roster = players(meta)
    outfield = set(roster.loc[(roster.team_id == team_id) & (roster.role != "GK"), "player_id"])
    frames = np.sort(store["frame"].unique())
    fi = pd.Index(frames)
    pl = store[store["player_id"].isin(outfield)].copy()
    pl["slot"] = pl.groupby("frame").cumcount()
    pl = pl[pl["slot"] < 10]
    pos = np.full((len(frames), 10, 2), np.nan, np.float32)
    pos[fi.get_indexer(pl["frame"]), pl["slot"].to_numpy()] = pl[["x", "y"]].to_numpy()
    ball = np.full((len(frames), 2), np.nan, np.float32)
    b = store[store["player_id"] == BALL_ID]
    ball[fi.get_indexer(b["frame"])] = b[["x", "y"]].to_numpy()
    return frames, pos, ball


def _phase_sums(s: dict, pos: np.ndarray, ball: np.ndarray, half_length: float) -> None:
    """Add one phase (pos [T, 10, 2], ball [T, 2], rotated) to the sums s."""
    T = len(pos)
    ok = (np.isfinite(pos[..., 0]).sum(1) >= 9) & np.isfinite(ball).all(1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        last = np.nanmin(pos[..., 0], 1)
        centre = np.nanmean(pos, 1)
        compact = np.nanmean(np.linalg.norm(pos - centre[:, None], axis=-1), 1)
        near = np.nanmin(np.linalg.norm(pos - ball[:, None], axis=-1), 1)
    last[~ok] = np.nan
    cy = np.where(ok, centre[:, 1], np.nan)
    vals = {"last-line height": last + half_length, "ball gap": ball[:, 0] - last,
            "nearest to ball": near, "compactness": compact}
    s["frames"] += int(ok.sum())
    for m, v in vals.items():
        s[f"s:{m}"] += float(v[ok].sum())
    if T > SPAN + LAG:
        t = np.arange(T - SPAN - LAG)
        for g, line, axis in (("step-up gain", last, 0), ("shift gain", cy, 1)):
            db = ball[t + SPAN, axis] - ball[t, axis]
            dl = line[t + SPAN + LAG] - line[t + LAG]
            m = np.isfinite(db) & np.isfinite(dl)
            s[f"xy:{g}"] += float((db[m] * dl[m]).sum())
            s[f"xx:{g}"] += float((db[m] ** 2).sum())


def match_sums(match_id: int) -> pd.DataFrame:
    """Sums per (team, half, block) for both teams of a match."""
    meta = load_meta(match_id)
    store = load_frame_store(match_id)
    ph = load_phases(match_id)
    ph = ph[ph.team_out_of_possession_phase_type.isin(BLOCKS)]
    half_length = meta["pitch_length"] / 2
    rows = []
    for team_id in (meta["home_team"]["id"], meta["away_team"]["id"]):
        frames, pos, ball = _team_arrays(store, meta, team_id)
        acc = {}
        for r in ph[ph.team_out_of_possession_id == team_id].itertuples():
            lo, hi = np.searchsorted(frames, [r.frame_start, r.frame_end])
            if hi - lo < 2:
                continue
            p, b = pos[lo:hi], ball[lo:hi]
            if not defends_left(meta, team_id, r.period):
                p, b = -p, -b
            key = (r.period, r.team_out_of_possession_phase_type)
            _phase_sums(acc.setdefault(key, dict.fromkeys(SUMS, 0.0)), p, b, half_length)
        rows += [{"match_id": match_id, "team_id": team_id, "period": per, "block": blk, **s}
                 for (per, blk), s in acc.items()]
    return pd.DataFrame(rows)


def all_sums(match_ids) -> pd.DataFrame:
    """Cached sums for the given matches (computed on first use)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = []
    for mid in sorted(set(int(m) for m in match_ids)):
        path = CACHE / f"{mid}.v{VERSION}.parquet"
        if not path.exists():
            match_sums(mid).to_parquet(path, index=False)
        out.append(pd.read_parquet(path))
    return pd.concat(out, ignore_index=True)


def _values(s: pd.DataFrame, min_frames: float) -> tuple[np.ndarray, np.ndarray]:
    """Summed rows of one source (any number of rows per block) -> raw [18], missing [3]."""
    raw, miss = np.zeros((len(BLOCKS), len(FEATURES))), np.zeros(len(BLOCKS))
    tot = s.groupby("block")[SUMS].sum()
    for b, blk in enumerate(BLOCKS):
        if blk not in tot.index or tot.loc[blk, "frames"] < min_frames:
            miss[b] = 1
            continue
        r = tot.loc[blk]
        raw[b, :4] = [r[f"s:{m}"] / r["frames"] for m in MEANS]
        raw[b, 4:] = [r[f"xy:{g}"] / r[f"xx:{g}"] if r[f"xx:{g}"] > 0 else 0.0 for g in GAINS]
    return raw.ravel(), miss


def vectors(target: pd.DataFrame, source: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Raw style values per target window [n, 18], missing flags [n, 3] and the
    key (team, match, half) of each window. target / source: window catalogues;
    only the source's (team, match) pairs are used as style data."""
    src_tm = set(zip(source["team_id"], source["match_id"]))
    sums = all_sums(set(target["match_id"]) | {m for _, m in src_tm})
    keys = list(zip(target["team_id"], target["match_id"], target["period"]))
    cache = {}
    for team, match, period in set(keys):
        other = [m for t, m in src_tm if t == team and m != match]
        if other:
            s = sums[(sums.team_id == team) & sums.match_id.isin(other)]
            cache[(team, match, period)] = _values(s, MIN_SECONDS * STORE_FPS)
        else:
            s = sums[(sums.team_id == team) & (sums.match_id == match) & (sums.period != period)]
            cache[(team, match, period)] = _values(s, MIN_SECONDS * STORE_FPS / 2)
    raw = np.stack([cache[k][0] for k in keys]).astype(np.float32)
    miss = np.stack([cache[k][1] for k in keys]).astype(np.float32)
    return raw, miss, keys


class Candidates:
    """One-match style sources per target key. key_of [n windows] indexes
    `keys`; raw[k] [c_k, 18] and miss[k] [c_k, 3] are key k's candidates."""

    def __init__(self, keys, key_of, raw, miss):
        self.keys, self.key_of, self.raw, self.miss = keys, key_of, raw, miss


def candidates(target: pd.DataFrame, source: pd.DataFrame) -> Candidates:
    src_tm = set(zip(source["team_id"], source["match_id"]))
    sums = all_sums(set(target["match_id"]) | {m for _, m in src_tm})
    wkeys = list(zip(target["team_id"], target["match_id"], target["period"]))
    keys = sorted(set(wkeys))
    index = {k: i for i, k in enumerate(keys)}
    raw, miss = [], []
    for team, match, period in keys:
        other = sorted(m for t, m in src_tm if t == team and m != match)
        team_rows = sums[sums.team_id == team]
        if other:
            vals = [_values(team_rows[team_rows.match_id == m], MIN_SECONDS * STORE_FPS) for m in other]
        else:
            s = team_rows[(team_rows.match_id == match) & (team_rows.period != period)]
            vals = [_values(s, MIN_SECONDS * STORE_FPS / 2)]
        raw.append(np.stack([v[0] for v in vals]).astype(np.float32))
        miss.append(np.stack([v[1] for v in vals]).astype(np.float32))
    return Candidates(keys, np.array([index[k] for k in wkeys]), raw, miss)


def team_vector(team_id: int, source: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """A team's raw values from all its matches in the source set."""
    matches = set(source.loc[source.team_id == team_id, "match_id"])
    sums = all_sums(matches)
    return _values(sums[sums.team_id == team_id], MIN_SECONDS * STORE_FPS)


class Scaler:
    """z-scores per value from the training vectors (missing blocks left
    out); missing values become 0, flags appended."""

    def __init__(self, mean: np.ndarray, sd: np.ndarray):
        self.mean, self.sd = np.asarray(mean, np.float32), np.asarray(sd, np.float32)

    @classmethod
    def fit(cls, raw: np.ndarray, miss: np.ndarray, keys: list | None = None) -> "Scaler":
        """raw [n, 18], miss [n, 3]; with keys, one row per distinct key is used."""
        first = (np.unique(np.array([str(k) for k in keys]), return_index=True)[1]
                 if keys is not None else np.arange(len(raw)))
        r = raw[first]
        present = np.repeat(1 - miss[first], len(FEATURES), axis=1).astype(bool)
        mean = np.array([r[present[:, j], j].mean() for j in range(r.shape[1])])
        sd = np.array([r[present[:, j], j].std() for j in range(r.shape[1])])
        return cls(mean, np.where(sd > 0, sd, 1.0))

    def __call__(self, raw: np.ndarray, miss: np.ndarray) -> np.ndarray:
        z = (raw - self.mean) / self.sd
        z = z * np.repeat(1 - miss, len(FEATURES), axis=1)
        return np.concatenate([z, miss], axis=1).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean.tolist(), "sd": self.sd.tolist()}


def block_at_start(windows: pd.DataFrame) -> np.ndarray:
    """Defending phase type at each window's first frame ('' if none)."""
    out = np.full(len(windows), "", object)
    w = windows.reset_index(drop=True)
    for mid, idx in w.groupby("match_id").groups.items():
        ph = load_phases(mid)
        for i in idx:
            r = w.loc[i]
            m = ph[(ph.team_out_of_possession_id == r.team_id) & (ph.frame_start <= r.first_frame)
                   & (ph.frame_end > r.first_frame)]
            if len(m):
                out[i] = m.iloc[0].team_out_of_possession_phase_type
    return out
