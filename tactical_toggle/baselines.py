"""Simple forecasts of our 11 players that the stage 1 forecaster has to beat.

  stand-still    every player stays where they are at the window's first frame
  keep-running   every player keeps the velocity measured between frames 0 and 1,
                 kept inside the pitch. It sees frame 1 as well, i.e. 0.2 s more
                 than the forecaster, so it is a slightly generous baseline.

Error = distance in metres between forecast and real position of each of our
players, reported at 1, 2, ..., 10 s after the first frame, and averaged over
the window. Only real (not padded) frames count. Also reported on camera-
detected positions only, since estimated positions are less reliable targets.

  python -m tactical_toggle.baselines [--split stage1 --parts val train]
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch

from tactical_toggle.data.dataset import OURS, WindowDataset
from tactical_toggle.data.frames import STORE_FPS
from tactical_toggle.data.load import CACHE_ROOT

REPORT_DIR = CACHE_ROOT.parents[1] / "reports" / "baselines"
DT = 1 / STORE_FPS


def stand_still(pos: torch.Tensor) -> torch.Tensor:
    """pos [B, T, 23, 2] -> forecast of our players [B, T, 11, 2]."""
    return pos[:, :1, OURS].expand(-1, pos.shape[1], -1, -1)


def keep_running(pos: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    ours = pos[:, :, OURS]
    v = (ours[:, 1] - ours[:, 0]) / DT                                    # [B, 11, 2]
    t = torch.arange(pos.shape[1], dtype=pos.dtype) * DT                  # [T]
    out = ours[:, :1] + v[:, None] * t[None, :, None, None]
    out[:, 0] = ours[:, 0]
    half = (pitch / 2)[:, None, None, :]
    return torch.maximum(torch.minimum(out, half), -half)


def errors(pred: torch.Tensor, ds: WindowDataset) -> dict[str, torch.Tensor]:
    """Distance per window, frame and player, with the masks that apply."""
    real = ds.pos[:, :, OURS]
    d = (pred.to(real.device) - real).norm(dim=-1)                                        # [B, T, 11]
    valid = ds.fmask[:, :, None].expand_as(d)
    return {"d": d, "valid": valid, "detected": valid & ds.det[:, :, OURS]}


def baseline_preds(ds: WindowDataset) -> dict[str, torch.Tensor]:
    return {"stand-still": stand_still(ds.pos), "keep-running": keep_running(ds.pos, ds.pitch)}


def table(ds: WindowDataset, preds: dict[str, torch.Tensor] | None = None) -> pd.DataFrame:
    """Error table for forecasts of our players [N, T, 11, 2] (default: the baselines)."""
    rows = []
    preds = baseline_preds(ds) if preds is None else preds
    gk = torch.zeros(11, dtype=torch.bool)
    gk[0] = True
    for name, pred in preds.items():
        e = errors(pred, ds)
        for targets in ("all", "detected"):
            mask = e["valid"] if targets == "all" else e["detected"]
            for who, sel in (("outfield", ~gk), ("keeper", gk)):
                d, m = e["d"][:, :, sel], mask[:, :, sel]
                row = {"baseline": name, "targets": targets, "players": who}
                for s in range(1, 11):
                    f = s * STORE_FPS
                    if f < d.shape[1]:
                        mm = m[:, f]
                        row[f"{s}s"] = float(d[:, f][mm].mean()) if mm.any() else float("nan")
                    else:   # last frame of a 50-frame window is 9.8 s
                        mm = m[:, -1]
                        row[f"{s}s"] = float(d[:, -1][mm].mean())
                row["window mean"] = float(d[m].mean())
                rows.append(row)
    return pd.DataFrame(rows)


def coverage(ds: WindowDataset) -> pd.Series:
    """Share of windows that still have a real frame at 1, ..., 10 s."""
    f = [min(s * STORE_FPS, ds.fmask.shape[1] - 1) for s in range(1, 11)]
    return pd.Series([float(ds.fmask[:, i].float().mean()) for i in f],
                     index=[f"{s}s" for s in range(1, 11)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", default="stage1")
    p.add_argument("--parts", nargs="+", default=["val", "train"])
    a = p.parse_args(argv)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for part in a.parts:
        ds = WindowDataset.from_split(a.split, part)
        t = table(ds)
        path = REPORT_DIR / f"{a.split}_{part}.csv"
        t.to_csv(path, index=False)
        print(f"\n== {a.split} {part}: {len(ds):,} windows -> {path}")
        print("windows with a real frame at:", coverage(ds).round(2).to_dict())
        print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
