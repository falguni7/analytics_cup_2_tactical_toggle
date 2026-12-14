"""Train the stage 1 forecaster on the stage 1 split (PLAN.md sections 3-4).

  - Rollout training from the start (no teacher forcing), with a curriculum on
    the rollout length: 1 s, 2 s, 3 s, 5 s, 7 s, then the full window.
  - Mirror augmentation: y -> -y for a random half of each batch.
  - Validation: full 10 s rollout on stage 1 validation every epoch; the best
    checkpoint (lowest window-mean error of outfield players) is kept, chosen
    only once the curriculum has reached the full window.
  - At the end the best model is compared with the baselines on validation.
  - Conditioning vector per window (`Conditioning`), added to our players:
      --style    the team's hand-made style (21 numbers,
                 tactical_toggle/data/style_features.py) from ONE other match of
                 the team (else the other half of the same match), drawn anew
                 for every window and epoch, z-scored with training statistics
                 (saved in the checkpoint). Validation: one fixed draw (seed 0)
                 of a training match of the team.
      --context  minute, game state, home at the window's first frame
                 (7 numbers, tactical_toggle/data/context.py).
      --system   system token, 1 number at the end: 0 = back four, 1 = back
                 three (named formation, data/formations.py). With it, the style source is always the
                 team's back-four matches, so a back-three window gets the
                 team's back-four style.
  - --split joint_<fold> (PLAN.md, data split for the joint design): trains on
    back four and back three together at their natural proportions, and
    validates on both sides of the validation match (val_b4, val_b3); the best
    checkpoint has the lowest equal-weighted mean of the two.

  python -m tactical_toggle.train_stage1 [--epochs 40 --device cuda]
  python -m tactical_toggle.train_stage1 --split joint_sydney --style --context --system
  python -m tactical_toggle.train_stage1 --smoke     (tiny CPU check)

Runs go to runs/stage1/<name>/ (git-ignored): args.json, log.csv, best.pt,
val_table.csv.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import baseline_preds, table
from tactical_toggle.data import context as cx
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.dataset import WindowDataset
from tactical_toggle.data.formations import system_of  # noqa: F401  (re-exported: many scripts import it from here)
from tactical_toggle.data.download import PROJECT_ROOT
from tactical_toggle.model.forecaster import Forecaster, stage1_loss

RUNS_DIR = PROJECT_ROOT / "runs" / "stage1"
KEYS = ["pos", "detected", "frame_mask", "team", "is_gk", "ball_z"]


def tensors(ds: WindowDataset, device) -> dict[str, torch.Tensor]:
    t = {"pos": ds.pos, "detected": ds.det, "frame_mask": ds.fmask, "team": ds.team,
         "is_gk": ds.is_gk, "ball_z": ds.ball_z}
    return {k: v.to(device) for k, v in t.items()}


class Conditioning:
    """Builds the conditioning vector [style (21) | context (7) | system (1)] of windows.

    Style sources are one-match candidates (style_features.candidates) with the
    training back-four windows as source; training draws one per window and step."""

    def __init__(self, ds_tr: WindowDataset, style: bool, context: bool, device, scaler=None,
                 system: bool = False):
        self.style, self.context, self.system, self.device = style, context, system, device
        self.dim = sf.N_STYLE * style + cx.N_CONTEXT * context + system
        w = ds_tr.windows
        self.source = w[system_of(w) == 0]                  # style always from back-four matches
        self.scaler = scaler
        if style and scaler is None:
            # each distinct one-match vector once (a team with many matches would
            # otherwise count every vector once per key that can draw it)
            bank = sf.candidates(self.source, self.source)
            u = np.unique(np.concatenate([np.concatenate(bank.raw), np.concatenate(bank.miss)], 1), axis=0)
            self.scaler = sf.Scaler.fit(u[:, :-len(sf.BLOCKS)], u[:, -len(sf.BLOCKS):])

    def bank(self, ds: WindowDataset) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scaled candidates [keys, max candidates, 21], counts [keys], key per window [n]."""
        b = sf.candidates(ds.windows, self.source)
        cmax = max(len(r) for r in b.raw)
        cand = np.zeros((len(b.keys), cmax, sf.N_STYLE), np.float32)
        for k, (r, m) in enumerate(zip(b.raw, b.miss)):
            cand[k, :len(r)] = self.scaler(r, m)
        t = lambda x: torch.as_tensor(x, device=self.device)
        return t(cand), t(np.array([len(r) for r in b.raw])), t(b.key_of)

    def data(self, ds: WindowDataset, seed: int = 0, system: float | None = None) -> dict:
        """Tensors to merge into a dataset's dict: 'cond' with a fixed style draw
        (seed), plus 'style_key' (for training draws), 'context' and 'system'
        (the real one, or `system` for every window: the toggle)."""
        parts, out = [], {}
        if self.style:
            cand, count, key = self.bank(ds)
            self._cand, self._count = cand, count
            g = torch.Generator().manual_seed(seed)
            pick = (torch.rand(len(count), generator=g) * count.cpu()).long().to(self.device)
            parts.append(cand[key, pick[key]])
            out["style_key"] = key
        if self.context:
            ctx = torch.as_tensor(cx.context(ds.windows), device=self.device)
            parts.append(ctx)
            out["context"] = ctx
        if self.system:
            sys_ = system_of(ds.windows) if system is None else np.full(len(ds), system, np.float32)
            out["system"] = torch.as_tensor(sys_, device=self.device)[:, None]
            parts.append(out["system"])
        out["cond"] = torch.cat(parts, dim=1)
        return out

    def draw(self, batch: dict, gen: torch.Generator) -> torch.Tensor:
        """Training: a fresh one-match style per window, plus its context.
        Uses the bank of the last `data` call (call it on the training set last)."""
        parts = []
        if self.style:
            k = batch["style_key"]
            c = (torch.rand(len(k), generator=gen) * self._count[k].cpu()).long().to(self.device)
            parts.append(self._cand[k, c])
        if self.context:
            parts.append(batch["context"])
        if self.system:
            parts.append(batch["system"])
        return torch.cat(parts, dim=1)

    def state(self) -> dict:
        return {"style": self.style, "context": self.context, "system": self.system,
                "scaler": self.scaler.state() if self.scaler else None}


def take(data: dict, idx: torch.Tensor) -> dict:
    return {k: v[idx] for k, v in data.items()}


def mirror(batch: dict, gen: torch.Generator) -> dict:
    flip = torch.rand(batch["pos"].shape[0], generator=gen) < 0.5
    if flip.any():
        pos = batch["pos"].clone()
        pos[flip.to(pos.device), ..., 1] *= -1
        batch = {**batch, "pos": pos}
    return batch


@torch.no_grad()
def rollout(model: Forecaster, data: dict, batch: int = 256) -> torch.Tensor:
    """Full rollout of every window in data (data["cond"] used if present)."""
    model.eval()
    n = data["pos"].shape[0]
    out = []
    for i in range(0, n, batch):
        idx = torch.arange(i, min(i + batch, n), device=data["pos"].device)
        out.append(model(take(data, idx)).cpu())
    return torch.cat(out)


def summary(tab: pd.DataFrame, name: str) -> dict:
    r = tab[(tab.baseline == name) & (tab.targets == "all") & (tab.players == "outfield")].iloc[0]
    return {"val_2s": r["2s"], "val_5s": r["5s"], "val_10s": r["10s"], "val_mean": r["window mean"]}


def horizon_for(epoch: int, curriculum: list[int], per_stage: int) -> int:
    return curriculum[min(epoch // per_stage, len(curriculum) - 1)]


def main(argv=None):
    p = argparse.ArgumentParser(description="Train the stage 1 forecaster.")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--curriculum", default="6,11,16,26,36,50", help="rollout lengths in frames")
    p.add_argument("--epochs-per-stage", type=int, default=2)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--time-budget", type=float, default=None,
                   help="hours; stop before the next epoch would exceed it, then write the final table")
    p.add_argument("--stop-after", type=int, default=None,
                   help="last epoch to run (0-based); the schedule still spans --epochs (replays a time-budget stop)")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="use only the first N windows (debug)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--style", action="store_true", help="hand-made style vector from one other match of the team")
    p.add_argument("--context", action="store_true", help="minute, game state and home at the first frame")
    p.add_argument("--system", action="store_true", help="system token: 0 back four, 1 back three")
    p.add_argument("--split", default="stage1", help="stage1, or joint_<fold> (back four + back three)")
    p.add_argument("--smoke", action="store_true", help="tiny model, 256 windows, 2 epochs, CPU")
    a = p.parse_args(argv)
    if a.smoke:
        a.limit, a.epochs, a.d, a.blocks, a.heads, a.batch = 256, 2, 32, 2, 2, 32
        a.curriculum, a.epochs_per_stage, a.name = "6,50", 1, a.name or "smoke"

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    name = a.name or time.strftime("%Y%m%d_%H%M%S")
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    curriculum = [int(x) for x in a.curriculum.split(",")]
    full = curriculum[-1]

    joint = a.split.startswith("joint")
    if joint and not a.system:
        print("note: joint split without --system (no system token)", flush=True)
    ds_tr = WindowDataset.from_split(a.split, "train")
    vsets = {p: WindowDataset.from_split(a.split, p) for p in (("val_b4", "val_b3") if joint else ("val",))}
    if a.limit:
        for ds in (ds_tr, *vsets.values()):
            if a.smoke and joint and ds is ds_tr:    # keep both systems in the smoke set
                keep = np.r_[np.flatnonzero(system_of(ds.windows) == 0)[:a.limit // 2],
                             np.flatnonzero(system_of(ds.windows) == 1)[:a.limit // 2]]
            else:
                keep = np.arange(min(a.limit, len(ds)))
            ds.windows = ds.windows.iloc[keep].reset_index(drop=True)
            for attr in ("pos", "ball_z", "det", "fmask", "team", "is_gk", "pid", "pitch"):
                setattr(ds, attr, getattr(ds, attr)[keep])
    tr = tensors(ds_tr, a.device)
    vas = {p: tensors(ds, a.device) for p, ds in vsets.items()}
    n3 = int(system_of(ds_tr.windows).sum())
    print(f"split {a.split}: train {len(ds_tr):,} windows ({n3:,} back three, {n3 / len(ds_tr):.1%}); "
          + ", ".join(f"{p} {len(ds):,}" for p, ds in vsets.items()) + f" on {a.device}", flush=True)

    cond = None
    if a.style or a.context or a.system:
        cond = Conditioning(ds_tr, a.style, a.context, a.device, system=a.system)
        for part, ds in vsets.items():
            vas[part].update(cond.data(ds))
        tr.update(cond.data(ds_tr))          # last: draws use the training bank
        print(f"conditioning: style={a.style} context={a.context} system={a.system}, {cond.dim} numbers",
              flush=True)
    model = Forecaster(a.d, a.blocks, a.heads, a.dropout, cond_dim=cond.dim if cond else 0).to(a.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {n_params:,} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(ds_tr) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.05)

    log, best, bad = [], math.inf, 0
    start = time.time()
    first_full = next(e for e in range(a.epochs + 10**6) if horizon_for(e, curriculum, a.epochs_per_stage) == full)
    for epoch in range(a.epochs):
        H = horizon_for(epoch, curriculum, a.epochs_per_stage)
        model.train()
        t0, tot, parts = time.time(), 0.0, {}
        perm = torch.randperm(len(ds_tr), generator=gen)
        batches = [perm[i:i + a.batch] for i in range(0, len(perm), a.batch)]
        for b in batches[:steps_per_epoch]:
            batch = take(tr, b.to(a.device))
            if cond is not None:
                batch["cond"] = cond.draw(batch, gen)
            if not a.no_mirror:
                batch = mirror(batch, gen)
            pred = model(batch, horizon=H)
            loss, comp = stage1_loss(pred, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            for k, v in comp.items():
                parts[k] = parts.get(k, 0.0) + v
        nb = steps_per_epoch
        s = {}
        for part, ds in vsets.items():
            sp = summary(table(ds, {"model": rollout(model, vas[part])}), "model")
            s.update(sp if part == "val" else {f"{part}_{k[4:]}": v for k, v in sp.items()})
        if joint:                             # equal weight to both systems
            s["val_mean"] = (s["val_b4_mean"] + s["val_b3_mean"]) / 2
        row = {"epoch": epoch, "horizon": H, "train_loss": tot / nb,
               **{f"train_{k}": v / nb for k, v in parts.items()}, **s,
               "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

        if epoch >= first_full:
            if s["val_mean"] < best:
                best, bad = s["val_mean"], 0
                torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                            "args": vars(a), "cond": cond and cond.state()}, out / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"early stop at epoch {epoch}", flush=True)
                    break
        if a.stop_after is not None and epoch >= a.stop_after:
            print(f"stopped after epoch {epoch} (--stop-after)", flush=True)
            break
        if a.time_budget is not None:
            next_epoch = row["seconds"] * horizon_for(epoch + 1, curriculum, a.epochs_per_stage) / H
            if time.time() - start + 1.2 * next_epoch > a.time_budget * 3600:
                print(f"time budget reached after epoch {epoch}", flush=True)
                break

    if not (out / "best.pt").exists():
        torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                    "args": vars(a), "cond": cond and cond.state()}, out / "best.pt")
    ck = torch.load(out / "best.pt", map_location=a.device)
    model.load_state_dict(ck["model"])
    pd.set_option("display.width", 200)
    tabs = []
    for part, ds in vsets.items():
        tab = table(ds, {**baseline_preds(ds), "forecaster": rollout(model, vas[part])})
        tabs.append(tab.assign(part=part))
        print(f"\nbest epoch {ck['epoch']}, {a.split} {part} ({len(ds):,} windows):")
        print(tab.round(2).to_string(index=False))
    pd.concat(tabs).to_csv(out / "val_table.csv", index=False)


if __name__ == "__main__":
    main()
