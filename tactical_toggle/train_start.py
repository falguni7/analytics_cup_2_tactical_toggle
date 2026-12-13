"""Train the stage 2 start model (conditional flow matching, PLAN.md section 3).

  - Samples: defending spell starts (tactical_toggle/data/start_dataset.py) of
    the joint split's fold: train = every match except the validation match
    (data/splits.py JOINT_VAL_MATCH) and the fold's test matches; both systems at their natural share.
  - Conditioning as joint stage 1: [style 21 | context 7 | system 1], style
    from the team's back-four matches, a fresh one-match draw per sample and
    step; plus the start type and loss location (`extra`). `--no-style` drops
    the style part: [context 7 | system 1].
  - y-mirror augmentation.
  - `--b3-share 0.5`: every batch draws this share from back-three starts
    (balanced batches; default: natural share, about 11%). An epoch keeps
    the same number of steps.
  - `--templates`: formation templates (tactical_toggle/templates.py). Every
    player gets his home in his named formation's template (data/formations.py);
    the model learns the displacement from it. Training pairs homes and players
    by matching settled positions to the slots (templates.matched_homes);
    sampling uses the template's homes in slot order.
  - At every sampled evaluation the toggle gap is logged (not used for
    selection): toggled minus real, mean back-five width and deep-line width
    of the samples, per side of the validation match. Toggled = the other
    system token, and with --templates also the other system's template
    (`--toggle-to-b3` for back-four sides, `--toggle-to-b4` for back-three sides).
  - Validation every epoch: the flow-matching loss with fixed noise, per side
    of the validation match. Every `--sample-every` epochs: N samples per
    start and the energy score (evaluate_start.py) per side; the best
    checkpoint has the lowest equal-weighted mean of the two sides' energy
    scores, and early stopping counts these evaluations.
  - `--exclude-set-piece` leaves starts that SkillCorner calls defending set
    play (corners, free kicks near our box) out of training and selection.

  python -m tactical_toggle.train_start --fold sydney
  python -m tactical_toggle.train_start --smoke        (tiny check)

Runs go to runs/start/<name>/ (git-ignored): args.json, log.csv, best.pt.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from tactical_toggle.data.download import PROJECT_ROOT
from tactical_toggle.data.start_dataset import N_EXTRA, SCALE, StartDataset, mirror_features
from tactical_toggle.evaluate_start import sample_scores
from tactical_toggle.data.formations import formation_of
from tactical_toggle.model.start_flow import StartFlow
from tactical_toggle.templates import load_templates, matched_homes, template_homes
from tactical_toggle.shape import shape_measures
from tactical_toggle.train_stage1 import Conditioning, system_of, take

RUNS_DIR = PROJECT_ROOT / "runs" / "start"
SIDES = (("b4", 0.0), ("b3", 1.0))


def main(argv=None):
    p = argparse.ArgumentParser(description="Train the stage 2 start model.")
    p.add_argument("--fold", default="sydney")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--ctx-blocks", type=int, default=1)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--sample-every", type=int, default=5, help="epochs between sampled evaluations")
    p.add_argument("--n-samples", type=int, default=20)
    p.add_argument("--steps", type=int, default=20, help="Euler steps when sampling")
    p.add_argument("--patience", type=int, default=12, help="sampled evaluations without improvement")
    p.add_argument("--exclude-set-piece", action="store_true")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--no-style", action="store_true", help="condition on context and system only")
    p.add_argument("--b3-share", type=float, default=None, help="share of back-three starts per batch (default: natural)")
    p.add_argument("--templates", action="store_true", help="learn displacements from formation templates")
    p.add_argument("--toggle-to-b3", default="3-4-3", help="template for toggling back-four sides (logged gap)")
    p.add_argument("--toggle-to-b4", default="4-4-2", help="template for toggling back-three sides (logged gap)")
    p.add_argument("--time-budget", type=float, default=None, help="hours")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--smoke", action="store_true", help="few starts, 2 epochs, 4 samples")
    a = p.parse_args(argv)
    if a.smoke:
        a.epochs, a.sample_every, a.n_samples, a.steps, a.name = 2, 1, 4, 4, a.name or "smoke"

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    name = a.name or time.strftime("%Y%m%d_%H%M%S")
    out = RUNS_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    data = StartDataset.from_starts(a.fold, parts=("train", "val"))
    w = data.windows
    use = np.ones(len(w), bool)
    if a.exclude_set_piece:
        use &= (w["category"] != "set piece").to_numpy()
    if a.smoke:                                       # a few of each system and part
        rank = w.groupby([w["part"], system_of(w)]).cumcount().to_numpy()
        use &= rank < 64
    data = data.subset(use)
    w = data.windows
    train = data.subset(w["part"] == "train")
    vals = {k: data.subset((w["part"] == "val") & (system_of(w) == s)) for k, s in SIDES}
    n3 = int(system_of(train.windows).sum())
    print(f"fold {a.fold}: train {len(train):,} starts ({n3:,} back three, {n3 / len(train):.1%}), "
          + ", ".join(f"val {k} {len(v):,}" for k, v in vals.items())
          + f"; dropped while loading: {len(data.dropped)} on {a.device}", flush=True)

    cond = Conditioning(train, not a.no_style, True, a.device, system=True)
    vdata = {k: {**v.features(a.device), **cond.data(v)} for k, v in vals.items()}
    tr = {**train.features(a.device), **cond.data(train)}          # last: draws use the training bank
    if a.templates:
        tpl = load_templates(a.fold)
        t = lambda x: torch.as_tensor(x / SCALE, device=a.device)
        tr["home"] = t(matched_homes(train, formation_of(train.windows), tpl))
        for k, v in vals.items():
            f = formation_of(v.windows)
            vdata[k]["home"] = t(matched_homes(v, f, tpl))          # aligned with the players: validation loss
            vdata[k]["home_template"] = t(template_homes(f, tpl))   # slot order: sampling
            other = a.toggle_to_b3 if k == "b4" else a.toggle_to_b4
            vdata[k]["home_toggled"] = t(template_homes([other] * len(v), tpl))
        print(f"templates: {', '.join(sorted(tpl))}; toggle back four -> {a.toggle_to_b3}, back three -> "
              f"{a.toggle_to_b4}", flush=True)
    model = StartFlow(cond.dim, N_EXTRA, a.d, a.blocks, a.ctx_blocks, a.heads, a.ffn, a.dropout,
                      homes=a.templates).to(a.device)
    b3_idx = torch.as_tensor(np.flatnonzero(system_of(train.windows) == 1))
    b4_idx = torch.as_tensor(np.flatnonzero(system_of(train.windows) == 0))
    print(f"model: {sum(x.numel() for x in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = math.ceil(len(train) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.05)

    @torch.no_grad()
    def val_loss(d: dict) -> float:
        model.eval()
        g = torch.Generator().manual_seed(1234)
        tot, n = 0.0, 0
        for i in range(0, len(d["target"]), 256):
            b = {k: v[i:i + 256] for k, v in d.items()}
            for _ in range(4):                                     # 4 noise / time draws per start
                tot += model.loss(b, g).item() * len(b["target"])
                n += len(b["target"])
        return tot / n

    def for_sampling(d: dict, toggled: bool = False) -> dict:
        """The batch to sample from: template homes (real or toggled formation), token flipped if toggled."""
        d = dict(d)
        if toggled:
            d["cond"] = d["cond"].clone()
            d["cond"][:, -1] = 1.0 - d["cond"][:, -1]   # flip the token only (no cond.data: keeps the style bank)
        if a.templates:
            d["home"] = d["home_toggled" if toggled else "home_template"]
        return d

    @torch.no_grad()
    def val_sampled(d: dict) -> dict:
        model.eval()
        g = torch.Generator().manual_seed(4321)
        d = for_sampling(d)
        s = torch.cat([model.sample({k: v[i:i + 64] for k, v in d.items()}, a.n_samples, a.steps, g).cpu()
                       for i in range(0, len(d["target"]), 64)])
        sc = sample_scores((s * SCALE).numpy(), (d["target"].cpu() * SCALE).numpy(), pairs=50)
        return sc.mean().to_dict()

    @torch.no_grad()
    def toggle_gap(d: dict, n: int = 8) -> dict:
        """Toggled minus real: mean back-five width and deep-line width of n samples per start (m)."""
        model.eval()
        res = {}
        for toggled in (False, True):
            dt = for_sampling(d, toggled)
            g = torch.Generator().manual_seed(99)
            s = torch.cat([model.sample({k: v[i:i + 64] for k, v in dt.items()}, n, a.steps, g).cpu()
                           for i in range(0, len(dt["target"]), 64)])
            m = shape_measures((s * SCALE).numpy(), 105.0)
            res[toggled] = {k: float(m[k].mean()) for k in ("back-five width", "deep-line width")}
        return {"b5w": res[True]["back-five width"] - res[False]["back-five width"],
                "dlw": res[True]["deep-line width"] - res[False]["deep-line width"]}

    def batches():
        """Index batches for one epoch: natural share, or `--b3-share` from back-three starts."""
        if a.b3_share is None:
            return torch.randperm(len(train), generator=gen).split(a.batch)
        n3 = max(1, round(a.batch * a.b3_share))
        out = []
        for _ in range(steps_per_epoch):
            i3 = b3_idx[torch.randint(len(b3_idx), (n3,), generator=gen)]
            i4 = b4_idx[torch.randint(len(b4_idx), (a.batch - n3,), generator=gen)]
            out.append(torch.cat([i3, i4]))
        return out

    log, best, bad, start = [], math.inf, 0, time.time()
    for epoch in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for idx in batches():
            b = take(tr, idx.to(a.device))
            b["cond"] = cond.draw(b, gen)
            if not a.no_mirror:
                b = mirror_features(b, torch.rand(len(idx), generator=gen) < 0.5)
            loss = model.loss(b, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        row = {"epoch": epoch, "train_loss": tot / steps_per_epoch,
               **{f"val_{k}_loss": val_loss(d) for k, d in vdata.items()}}
        sampled = (epoch + 1) % a.sample_every == 0 or epoch == a.epochs - 1
        if sampled:
            for k, d in vdata.items():
                row.update({f"val_{k}_{m.replace(' ', '_').replace('-', '_')}": v for m, v in val_sampled(d).items()})
            row["val_es"] = (row["val_b4_energy_score"] + row["val_b3_energy_score"]) / 2
            for k, d in vdata.items():
                row.update({f"val_{k}_gap_{m}": v for m, v in toggle_gap(d).items()})
        row.update(lr=sched.get_last_lr()[0], seconds=time.time() - t0)
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

        if sampled:
            if row["val_es"] < best:
                best, bad = row["val_es"], 0
                torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                            "args": vars(a), "cond": cond.state(), "fold": a.fold}, out / "best.pt")
            else:
                bad += 1
                if bad >= a.patience:
                    print(f"early stop at epoch {epoch}", flush=True)
                    break
        if a.time_budget is not None and time.time() - start + 1.5 * row["seconds"] > a.time_budget * 3600:
            print(f"time budget reached after epoch {epoch}", flush=True)
            break
    if not (out / "best.pt").exists():                # stopped before the first sampled evaluation
        torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                    "args": vars(a), "cond": cond.state(), "fold": a.fold}, out / "best.pt")
    print(f"best energy score (mean of both sides) {best:.3f} m", flush=True)


if __name__ == "__main__":
    main()
