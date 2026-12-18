"""Does the team's own style help? Full pipeline in the real formation, own style vs other teams' styles.

For each side of the match, every real spell start is predicted by the full pipeline (template start model,
10 samples, then the stage 1 rollout against the replayed opponents and ball) in the side's real formation and
system, with the style vector of
  own          the side's own style: all its back-four training matches pooled
  team X       another training team's style, the same way (every training team with back-four matches)
Context and system stay real; only the 21 style numbers change, in both models at once. Error = metres per
player between predicted and real shapes (keeper to keeper, outfield matched), averaged over the 10 samples,
at 0 s (the start model), 2, 5 and 10 s, and the mean over 1-10 s (every second).

Per side: own vs the average over other teams, paired per start (90% interval from resampling starts), and how
many of the other teams' styles do worse than the own style (team-level mean error).

  python -m tactical_toggle.evaluate_style_swap --start-run runs/start/<name> --stage1-run runs/stage1/<name> \
      [--part test]

Output: reports/style_swap/<start run>/<part>/ (git-ignored): per_team.csv, per_start.csv, report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.formations import system_of
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.evaluate_pipeline import load_stage1, rollout_from
from tactical_toggle.evaluate_start import load_start_model, sample_metres, set_distance, start_homes
from tactical_toggle.toggle_card import paired
from tactical_toggle.train_stage1 import Conditioning

OUT_DIR = REPORT_DIR.parent / "style_swap"
TIMES = {"0 s": 0, "2 s": 10, "5 s": 25, "10 s": 49}
MEAN_FRAMES = list(range(5, 50, 5)) + [49]                # every second, 1-10 s


class StyleOverride:
    """A Conditioning whose style part is one fixed (scaled) vector for every window."""

    def __init__(self, cond: Conditioning, raw: np.ndarray, miss: np.ndarray):
        self.cond = cond
        self.vec = torch.as_tensor(cond.scaler(raw[None], miss[None])[0], device=cond.device)

    def data(self, ds, seed: int = 0, system: float | None = None) -> dict:
        out = self.cond.data(ds, seed=seed, system=system)
        out["cond"] = out["cond"].clone()
        out["cond"][:, :sf.N_STYLE] = self.vec
        return out


def errors(pred: np.ndarray, ds) -> pd.DataFrame:
    """pred [n, K, T, 11, 2] -> per start: error at TIMES and mean over 1-10 s (frames tracked in reality)."""
    real, fm = ds.pos[:, :, :11].numpy(), ds.fmask.numpy()
    K = pred.shape[1]
    d = lambda i, f: np.mean([set_distance(pred[i, k, f], real[i, f]) for k in range(K)]) if fm[i, f] else np.nan
    rows = []
    for i in range(len(ds)):
        r = {t: d(i, f) for t, f in TIMES.items()}
        r["mean 1-10 s"] = np.nanmean([d(i, f) for f in MEAN_FRAMES]) if fm[i, MEAN_FRAMES].any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start-run", type=Path, required=True)
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--part", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="first N starts per side (debug)")
    ap.add_argument("--max-teams", type=int, default=None, help="first N other teams (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.start_run.name / a.part
    out.mkdir(parents=True, exist_ok=True)

    smodel, ck = load_start_model(a.start_run, a.device)
    s1, c1 = load_stage1(a.stage1_run, f"joint_{ck['fold']}", a.device)
    data = StartDataset.from_starts(ck["fold"], parts=("train", a.part))
    train = data.subset(data.windows["part"] == "train")
    c = ck["cond"]
    c2 = Conditioning(train, c["style"], c["context"], a.device, sf.Scaler(**c["scaler"]) if c["scaler"] else None,
                      system=c["system"])
    if not (c2.style and c1.style):
        raise SystemExit("both models must use the style")
    src = c2.source                                           # training back-four windows (both models' source)
    names = src.drop_duplicates("team_id").set_index("team_id")["team"].to_dict()

    rows, per_start = [], []
    for real_tok in (0.0, 1.0):
        ds = data.subset((data.windows["part"] == a.part) & (system_of(data.windows) == real_tok))
        if a.limit:
            ds = ds.subset(np.arange(len(ds)) < a.limit)
        own = int(ds.windows.team_id.iloc[0])
        side = ds.windows.team.iloc[0]
        if own not in names:
            print(f"{side}: no back-four training match, skipped", flush=True)
            continue
        others = [t for t in sorted(names) if t != own][:a.max_teams]
        homes = start_homes(smodel, ck, ds)
        for team in [own] + others:
            raw, miss = sf.team_vector(team, src)
            st = torch.as_tensor(sample_metres(smodel, ds, StyleOverride(c2, raw, miss), a.device, a.k, a.steps,
                                               homes=homes))
            pred = rollout_from(s1, StyleOverride(c1, *sf.team_vector(team, c1.source)), ds, st, real_tok, a.device)
            e = errors(pred, ds).assign(side=side, style="own" if team == own else names[team],
                                        start=np.arange(len(ds)))
            per_start.append(e)
            print(f"{side}, style {'own' if team == own else names[team]}: "
                  f"0 s {e['0 s'].mean():.2f}, 10 s {e['10 s'].mean():.2f}, mean {e['mean 1-10 s'].mean():.2f} m",
                  flush=True)

    P = pd.concat(per_start, ignore_index=True)
    P.to_csv(out / "per_start.csv", index=False)
    cols = list(TIMES) + ["mean 1-10 s"]
    report = []
    for side, g in P.groupby("side", sort=False):
        own = g[g["style"] == "own"].set_index("start")[cols]
        oth = g[g["style"] != "own"]
        oth_mean = oth.groupby("start")[cols].mean()
        team_means = oth.groupby("style")[cols].mean()
        for col in cols:
            rows.append({"side": side, "time": col, "own style (m)": own[col].mean(),
                         "other teams' styles (m)": oth_mean[col].mean(),
                         "other teams worse than own": f"{int((team_means[col] > own[col].mean()).sum())} of {len(team_means)}",
                         **paired(oth_mean[col].reindex(own.index), own[col])})
        report.append(f"\n{side}: mean error per other team's style (m)\n"
                      f"{team_means.round(3).sort_values('mean 1-10 s').to_string()}\n"
                      f"own style: {own.mean().round(3).to_dict()}\n")
    R = pd.DataFrame(rows).rename(columns={"toggled - real template": "others minus own (m)"})
    R.to_csv(out / "per_team.csv", index=False)
    pd.set_option("display.width", 230)
    txt = ("Own style vs other teams' styles, full pipeline in the real formation. "
           "'others minus own' > 0: the own style predicts better (paired per start, 90% interval)\n"
           + R.round(3).to_string(index=False) + "\n" + "".join(report))
    print(txt)
    (out / "report.txt").write_text(txt)
    print("saved", out)


if __name__ == "__main__":
    main()
