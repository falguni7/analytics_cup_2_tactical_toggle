"""Evaluate the stage 2 start model (tactical_toggle/train_start.py) on the validation match.

Our outfield players are an unordered set, so every distance between two
shapes is the set distance: keeper to keeper, outfield matched by the
Hungarian algorithm, mean metres per player.

  A  accuracy and spread, per side of the validation match (back four /
     back three), N samples per start:
       sample error   mean set distance of a sample to the real shape
       best-of-N      the closest of the N samples
       energy score   E d(X, real) - 1/2 E d(X, X'); rewards accuracy and the
                      right spread together (lower is better)
     next to a reference: the N training starts of the same system and start
     group (open play / restart) whose ball position is nearest ("what this
     kind of team usually looks like with the ball there").
  B  coverage of the shape measures (tactical_toggle/shape.py): how often the
     real value lies inside the central 50% / 90% of the samples (calibrated:
     about 0.5 / 0.9).
  C  the toggle: mean shape measures with the real token and the flipped
     token (homes models: also the other system's template, --toggle-to-b3 /
     --toggle-to-b4), next to the real shapes. A back three should widen the
     back five and raise the back-line count.
  D  sample error and energy score by reporting category (organized /
     transition / chaotic / set piece).

  python -m tactical_toggle.evaluate_start --run runs/start/<name> [--part val]

The test match is evaluated only with --part test, on request. Tables go to
reports/start/<run>/ (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.formations import formation_of
from tactical_toggle.data.start_dataset import SCALE, StartDataset
from tactical_toggle.model.start_flow import StartFlow
from tactical_toggle.shape import MEASURES, shape_measures
from tactical_toggle.templates import load_templates, template_homes
from tactical_toggle.train_stage1 import Conditioning, system_of

OUT_DIR = REPORT_DIR.parent / "start"


def set_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean metres per player between two shapes [11, 2]: keeper to keeper, outfield matched."""
    c = np.linalg.norm(a[1:, None] - b[None, 1:], axis=-1)
    r, k = linear_sum_assignment(c)
    return (np.linalg.norm(a[0] - b[0]) + c[r, k].sum()) / 11


def sample_scores(samples: np.ndarray, real: np.ndarray, pairs: int = 100, seed: int = 0) -> pd.DataFrame:
    """samples [B, N, 11, 2], real [B, 11, 2] in metres -> per start: sample error, best-of-N, energy score.
    The spread term of the energy score uses `pairs` random sample pairs."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, y in zip(samples, real):
        d = np.array([set_distance(x, y) for x in s])
        i, j = rng.integers(0, len(s), (2, pairs))
        keep = i != j
        spread = np.mean([set_distance(s[a], s[b]) for a, b in zip(i[keep], j[keep])]) if keep.any() else 0.0
        rows.append({"sample error": d.mean(), "best-of-N": d.min(), "energy score": d.mean() - 0.5 * spread,
                     "spread": spread})
    return pd.DataFrame(rows)


def coverage(samples: np.ndarray, real: np.ndarray, pitch_length: np.ndarray) -> pd.DataFrame:
    """Share of starts whose real shape measure lies in the central 50% / 90% of the samples."""
    ms = shape_measures(samples, pitch_length[:, None])
    mr = shape_measures(real, pitch_length)
    out = {}
    for k in MEASURES:
        row = {}
        for level in (0.5, 0.9):
            lo, hi = np.quantile(ms[k], [(1 - level) / 2, (1 + level) / 2], axis=1)
            row[f"in {level:.0%}"] = float(((mr[k] >= lo) & (mr[k] <= hi)).mean())
        row["sd across starts (real)"] = float(mr[k].std())
        row["sd within a start (samples)"] = float(ms[k].std(1).mean())
        out[k] = row
    return pd.DataFrame(out).T


def nearest_reference(train: StartDataset, ds: StartDataset, n: int) -> np.ndarray:
    """For each start in ds: the real shapes [n, 11, 2] of the n training starts with the same system
    and start group (open play / restart) whose ball position is nearest."""
    tw, w = train.windows, ds.windows
    tsys, sys_ = system_of(tw), system_of(w)
    tset, set_ = tw["set"].to_numpy(), w["set"].to_numpy()
    tball, ball = train.pos[:, 0, 22].numpy(), ds.pos[:, 0, 22].numpy()
    tshape = train.pos[:, 0, :11].numpy()
    out = np.zeros((len(ds), n, 11, 2), np.float32)
    for i in range(len(ds)):
        pool = np.flatnonzero((tsys == sys_[i]) & (tset == set_[i]))
        d = np.linalg.norm(tball[pool] - ball[i], axis=1)
        out[i] = tshape[pool[np.argsort(d)[:n]]]
    return out


def load_start_model(run: Path, device) -> tuple[StartFlow, dict]:
    ck = torch.load(run / "best.pt", map_location=device)
    m = StartFlow(**ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    return m.eval(), ck


def start_homes(model, ck: dict, ds, formation: str | None = None) -> np.ndarray | None:
    """Template homes [B, 11, 2] in metres for a homes model (None otherwise): each start's real named
    formation, or `formation` for every start (the toggle)."""
    if not model.homes:
        return None
    f = formation_of(ds.windows) if formation is None else [formation] * len(ds)
    return template_homes(f, load_templates(ck["fold"]))


def sample_metres(model, ds, cond, device, n, steps, system=None, seed=0, batch=64, homes=None) -> np.ndarray:
    """n samples per start [B, n, 11, 2] in metres; system overrides the token if given;
    homes [B, 11, 2] in metres (homes models, start_homes)."""
    data = {**ds.features(device), **cond.data(ds, system=system)}
    if homes is not None:
        data["home"] = torch.as_tensor(homes / SCALE, device=device)
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(ds), batch):
        b = {k: v[i:i + batch] for k, v in data.items()}
        out.append(model.sample(b, n, steps, gen).cpu())
    return (torch.cat(out) * SCALE).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--part", default="val", choices=["val", "test"])
    ap.add_argument("--n", type=int, default=50, help="samples per start")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--toggle-to-b3", default="3-4-3", help="template for toggling back-four sides (homes models)")
    ap.add_argument("--toggle-to-b4", default="4-4-2", help="template for toggling back-three sides (homes models)")
    ap.add_argument("--limit", type=int, default=None, help="first N starts per side (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.run.name / a.part
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    model, ck = load_start_model(a.run, a.device)
    data = StartDataset.from_starts(ck["fold"], parts=("train", a.part))
    train = data.subset(data.windows["part"] == "train")
    c = ck["cond"]
    cond = Conditioning(train, c["style"], c["context"], a.device, sf.Scaler(**c["scaler"]) if c["scaler"] else None, system=c["system"])
    report = []

    def show(title, df, name):
        df.to_csv(out / f"{name}.csv")
        txt = f"\n{title}\n{df.round(3).to_string()}"
        print(txt, flush=True)
        report.append(txt)

    tabA, tabB, tabC, tabD = [], [], [], []
    for side, real_tok in (("back four", 0.0), ("back three", 1.0)):
        ds = data.subset((data.windows["part"] == a.part) & (system_of(data.windows) == real_tok))
        if a.limit:
            ds = ds.subset(np.arange(len(ds)) < a.limit)
        real = ds.pos[:, 0, :11].numpy()
        L = ds.pitch[:, 0].numpy()
        s_real = sample_metres(model, ds, cond, a.device, a.n, a.steps, homes=start_homes(model, ck, ds))
        ref = nearest_reference(train, ds, a.n)
        for name, s in (("start model", s_real), ("nearest situations", ref)):
            sc = sample_scores(s, real)
            tabA.append({"side": side, "model": name, "starts": len(ds), **sc.mean().to_dict()})
            cv = coverage(s, real, L)
            tabB.append(cv.assign(side=side, model=name).reset_index(names="measure"))
            if name == "start model":
                cat = ds.windows["category"].fillna("none").to_numpy()
                for k in np.unique(cat):
                    tabD.append({"side": side, "category": k, "starts": int((cat == k).sum()),
                                 **sc[cat == k][["sample error", "energy score"]].mean().to_dict()})
        other = a.toggle_to_b3 if real_tok == 0 else a.toggle_to_b4
        s_flip = sample_metres(model, ds, cond, a.device, a.n, a.steps, system=1.0 - real_tok,
                               homes=start_homes(model, ck, ds, other))
        for name, shapes in (("real", real), (f"token {int(real_tok)} (real)", s_real.reshape(-1, 11, 2)),
                             (f"token {int(1 - real_tok)} (flipped)", s_flip.reshape(-1, 11, 2))):
            Ls = L if name == "real" else np.repeat(L, a.n)
            tabC.append({"side": side, "shapes": name, **{k: float(v.mean()) for k, v in shape_measures(shapes, Ls).items()}})

    show(f"A  {a.part}: accuracy and spread, {a.n} samples per start (m per player; lower is better)",
         pd.DataFrame(tabA).set_index(["side", "model"]), "A_scores")
    show("B  coverage of the shape measures (calibrated: in 50% ~ 0.5, in 90% ~ 0.9)",
         pd.concat(tabB).set_index(["side", "model", "measure"]), "B_coverage")
    show("C  toggle: mean shape measures, real vs flipped token", pd.DataFrame(tabC).set_index(["side", "shapes"]),
         "C_toggle")
    show("D  start model by reporting category", pd.DataFrame(tabD).set_index(["side", "category"]), "D_category")
    (out / "report.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()
