"""Does the forecaster use its conditioning vector (style, context)? (PLAN.md section 3)

Run on a stage 1 checkpoint trained with --style and/or --context, on the
stage 1 validation matches (whole matches, never trained on):

  S  style: own (one training match, as in training) / own (all training
     matches) / another team's (all its training matches; next team in a fixed
     rotation) / mean (zeros = the average training team). Context real.
  P  S split by the block phase at the window's first frame.
  X  context: real / shuffled across windows / game state forced level (0).
  G  what-if: game state forced to -1, 0, +1 and minute forced to 20 or 85
     (the rest real). Mean predicted shape over the window: last-line height
     (m from our goal), ball gap (ball x minus last line), compactness, and
     the error. A sensible model drops deeper and tighter when leading.

  python -m tactical_toggle.evaluate_style --run runs/stage1/<name>

Tables go to reports/style/<run>/ (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR, baseline_preds, errors, table
from tactical_toggle.data import context as cx
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.dataset import OURS, WindowDataset
from tactical_toggle.model.forecaster import Forecaster
from tactical_toggle.train_stage1 import Conditioning, rollout, tensors

OUT_DIR = REPORT_DIR.parent / "style"
COLS = ["2s", "5s", "10s", "window mean"]


def load(run: Path, ds_tr: WindowDataset, device: str) -> tuple[Forecaster, Conditioning]:
    ck = torch.load(run / "best.pt", map_location=device)
    c = ck.get("cond")
    if not c:
        raise ValueError(f"{run} has no conditioning vector")
    m = Forecaster(**ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    scaler = sf.Scaler(**c["scaler"]) if c["scaler"] else None
    return m.eval(), Conditioning(ds_tr, c["style"], c["context"], device, scaler)


def outfield(tab: pd.DataFrame, name: str) -> pd.Series:
    return tab[(tab.baseline == name) & (tab.targets == "all") & (tab.players == "outfield")].iloc[0][COLS]


def error_table(ds, preds) -> pd.DataFrame:
    tab = table(ds, preds)
    return pd.DataFrame({n: outfield(tab, n) for n in preds}).T


def style_variants(ds, tr, cond: Conditioning, base: dict, device) -> dict[str, torch.Tensor]:
    """Conditioning vectors with the style part swapped (context part kept)."""
    ctx = base["cond"][:, sf.N_STYLE:]
    sc = cond.scaler
    raw, miss, _ = sf.vectors(ds.windows, tr.windows)
    teams = sorted(tr.windows.team_id.unique())
    team_vec = {t: sc(*(x[None] for x in sf.team_vector(t, tr.windows)))[0] for t in teams}
    other = np.stack([team_vec[teams[(teams.index(t) + 1) % len(teams)] if t in teams else teams[0]]
                      for t in ds.windows.team_id])
    t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)
    own_one = base["cond"][:, :sf.N_STYLE]
    return {"own style (one match)": torch.cat([own_one, ctx], 1),
            "own style (all matches)": torch.cat([t(sc(raw, miss)), ctx], 1),
            "other team's style": torch.cat([t(other), ctx], 1),
            "mean style": torch.cat([torch.zeros_like(own_one), ctx], 1)}


def by_block(ds: WindowDataset, preds: dict) -> pd.DataFrame:
    block = pd.Series(sf.block_at_start(ds.windows)).where(lambda b: b.isin(sf.BLOCKS), "other").to_numpy()
    rows = {}
    for name, p in preds.items():
        e = errors(p, ds)
        d, v = e["d"][:, 1:, 1:], e["valid"][:, 1:, 1:]
        per_w = ((d * v).sum((1, 2)) / v.sum((1, 2)).clamp_min(1)).numpy()
        w = v.sum((1, 2)).numpy()
        rows[name] = {b: float((per_w * w)[block == b].sum() / w[block == b].sum()) for b in [*sf.BLOCKS, "other"]}
    out = pd.DataFrame(rows).T
    counts = pd.Series(block).value_counts()
    out.columns = [f"{c} ({counts.get(c, 0)})" for c in out.columns]
    return out


def shape(pred: torch.Tensor, ds: WindowDataset) -> dict:
    """Mean predicted shape of our outfield players over frames 1 .. of real frames."""
    p = pred[:, 1:, 1:11].numpy()
    m = ds.fmask[:, 1:].numpy()
    half = ds.pitch[:, 0].numpy()[:, None] / 2
    last = p[..., 0].min(-1)
    ball = ds.pos[:, 1:, 22, 0].numpy()
    compact = np.linalg.norm(p - p.mean(2, keepdims=True), axis=-1).mean(-1)
    f = lambda x: float(x[m].mean())
    return {"last-line height": f(last + half), "ball gap": f(ball - last), "compactness": f(compact)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.run.name
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    tr, va = (WindowDataset.from_split("stage1", s) for s in ("train", "val"))
    model, cond = load(a.run, tr, a.device)
    data = tensors(va, a.device)
    data.update(cond.data(va))
    report = []

    def show(title, df, name):
        df.to_csv(out / f"{name}.csv")
        txt = f"\n{title}\n{df.round(3).to_string()}"
        print(txt, flush=True)
        report.append(txt)

    run = lambda c: rollout(model, {**data, "cond": c})
    base = run(data["cond"])
    show("Stage 1 validation, outfield error (m)",
         error_table(va, {**baseline_preds(va), "model (real conditioning)": base}), "errors")

    if cond.style:
        preds = {k: run(v) for k, v in style_variants(va, tr, cond, data, a.device).items()}
        show("S  style swapped, outfield error (m)", error_table(va, preds), "S_style")
        show("P  style swapped, by block at the first frame (windows), outfield error (m)",
             by_block(va, preds), "P_by_block")

    if cond.context:
        s0 = sf.N_STYLE if cond.style else 0
        def with_ctx(ctx):
            return torch.cat([data["cond"][:, :s0], torch.as_tensor(ctx, device=a.device)], 1)
        g = torch.Generator().manual_seed(0)
        shuffled = data["cond"][:, s0:][torch.randperm(len(va), generator=g).to(a.device)]
        preds = {"real context": base, "shuffled context": run(torch.cat([data["cond"][:, :s0], shuffled], 1)),
                 "game state forced level": run(with_ctx(cx.context(va.windows, diff=0)))}
        show("X  context swapped, outfield error (m)", error_table(va, preds), "X_context")

        rows = {}
        cases = {"real": base, **{f"game state {d:+d}": run(with_ctx(cx.context(va.windows, diff=d)))
                                  for d in (-1, 0, 1)},
                 **{f"minute {m}": run(with_ctx(cx.context(va.windows, minute=m))) for m in (20, 85)}}
        for name, p in cases.items():
            rows[name] = {**shape(p, va), "error (window mean)": float(outfield(table(va, {"m": p}), "m")["window mean"])}
        rows["real data"] = shape(va.pos[:, :, OURS], va)
        show("G  what-if: mean predicted shape over the window (m)", pd.DataFrame(rows).T, "G_what_if")
    (out / "report.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()
