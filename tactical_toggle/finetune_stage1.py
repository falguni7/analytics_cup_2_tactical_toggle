"""Fine-tune joint stage 1 on the start of defending spells (PLAN.md, making the system token visible).

Why: most stage 1 training windows begin mid-spell, when the shape is already
formed, so the model copies the formation from the start positions and hardly
uses the system token. At a spell start the formation is not formed yet, so
the token is the clue for how the shape develops. In the pipeline stage 1
always starts there.

  - Data: the stage 2 starts (`StartDataset`, same anchors), each also shifted
    by the offsets (default 0, 0.4, ..., 2.0 s), followed by up to 10 s; the
    loss covers only frames that exist. Training: starts of the training
    matches of the joint fold. Validation: the validation match's starts at
    offset 0 only (the pipeline's case), back four and back three separately.
  - Model: the joint stage 1 checkpoint (--from), its conditioning (style,
    context, system token) and scaler unchanged; full 10 s rollouts, mirror
    augmentation, the stage 1 loss.
  - Balanced sampling: back-three windows make up --b3-share of every batch.
  - Selection: lowest equal-weighted mean of the val_b4 / val_b3 window-mean
    error (outfield, from the real start, real token): accuracy only.
  - Logged every epoch, not used for selection: the toggle gap on validation,
    deep-line width token 1 minus token 0 from the real starts at 5 s and 10 s.
    Epoch -1 is the starting checkpoint.

  python -m tactical_toggle.finetune_stage1 --from runs/stage1/<run>
  python -m tactical_toggle.finetune_stage1 --from runs/stage1/<run> --smoke   (tiny CPU check)

Runs go to runs/stage1/<name>/ (git-ignored): args.json, log.csv, best.pt
(same format as train_stage1, so evaluate_pipeline can load it), last.pt,
val_table.csv.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import table
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.evaluate_pipeline import load_stage1
from tactical_toggle.model.forecaster import stage1_loss
from tactical_toggle.shape import shape_measures
from tactical_toggle.train_stage1 import RUNS_DIR, mirror, rollout, summary, system_of, take, tensors

GAP_FRAMES = {"5s": 25, "10s": 49}


def toggle_gap(model, data: dict, ds: StartDataset) -> dict[str, float]:
    """Deep-line width, token 1 minus token 0, rolled out from the real starts (frames that exist).
    data: the dataset's tensors with its fixed conditioning; the token is the last number of 'cond'.
    (Not via Conditioning.data: that would replace the training style bank used by `draw`.)"""
    width = {}
    for tok in (0.0, 1.0):
        c = data["cond"].clone()
        c[:, -1] = tok
        pred = rollout(model, {**data, "cond": c}).numpy()
        width[tok] = shape_measures(pred, ds.pitch[:, 0].numpy()[:, None])["deep-line width"]
    fm = ds.fmask.numpy()
    return {t: float((width[1.0][fm[:, f], f] - width[0.0][fm[:, f], f]).mean()) for t, f in GAP_FRAMES.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--from", dest="init", type=Path, required=True, help="joint stage 1 run to start from")
    p.add_argument("--fold", default="sydney")
    p.add_argument("--offsets", default="0,0.4,0.8,1.2,1.6,2.0", help="seconds after the anchor")
    p.add_argument("--b3-share", type=float, default=0.5, help="share of back-three windows per batch")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    p.add_argument("--smoke", action="store_true", help="few windows, 2 epochs")
    a = p.parse_args(argv)
    if a.smoke:
        a.epochs, a.name = 2, a.name or "finetune_smoke"

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    out = RUNS_DIR / (a.name or "finetune_" + time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**vars(a), "init": str(a.init)}, indent=1))

    model, cond = load_stage1(a.init, f"joint_{a.fold}", a.device)
    init_ck = torch.load(a.init / "best.pt", map_location=a.device)
    ref = copy.deepcopy(model).eval()                                   # the starting model, for the final table
    if not cond.system:
        raise SystemExit("the starting run has no system token")

    offsets = [float(x) for x in a.offsets.split(",")]
    ds_tr = StartDataset.from_starts(a.fold, parts=("train",), offsets=offsets)
    ds_va = StartDataset.from_starts(a.fold, parts=("val",))
    sys_va = system_of(ds_va.windows)
    vsets = {"val_b4": ds_va.subset(sys_va == 0), "val_b3": ds_va.subset(sys_va == 1)}
    if a.smoke:
        sys_tr = system_of(ds_tr.windows)
        keep = np.zeros(len(ds_tr), bool)
        keep[np.flatnonzero(sys_tr == 0)[:96]] = keep[np.flatnonzero(sys_tr == 1)[:96]] = True
        ds_tr = ds_tr.subset(keep)
        vsets = {k: v.subset(np.arange(len(v)) < 24) for k, v in vsets.items()}

    vas = {k: {**tensors(ds, a.device), **cond.data(ds)} for k, ds in vsets.items()}
    tr = {**tensors(ds_tr, a.device), **cond.data(ds_tr)}       # last: style draws use the training bank
    sys_tr = system_of(ds_tr.windows)
    idx3, idx4 = (torch.as_tensor(np.flatnonzero(sys_tr == v)) for v in (1, 0))
    print(f"train {len(ds_tr):,} windows from {ds_tr.windows['spell_id'].nunique():,} starts, offsets {offsets} "
          f"({len(idx3):,} back three); " + ", ".join(f"{k} {len(v):,}" for k, v in vsets.items())
          + f"; start: {a.init} (epoch {init_ck['epoch']}) on {a.device}", flush=True)

    steps = math.ceil(len(ds_tr) / a.batch)
    n3 = int(round(a.batch * a.b3_share))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)

    def validate(row):
        for part, ds in vsets.items():
            sp = summary(table(ds, {"m": rollout(model, vas[part])}), "m")
            row.update({f"{part}_{k[4:]}": v for k, v in sp.items()})
            row.update({f"{part}_gap_{t}": v for t, v in toggle_gap(model, vas[part], ds).items()})
        row["val_mean"] = (row["val_b4_mean"] + row["val_b3_mean"]) / 2
        return row

    def save(epoch, name="best.pt"):
        torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                    "args": {**vars(a), "init": str(a.init), "split": f"joint_{a.fold}"},
                    "init_args": init_ck["args"], "cond": cond.state()}, out / name)

    log = [validate({"epoch": -1})]
    print(" ".join(f"{k}={v:.4g}" for k, v in log[0].items()), flush=True)
    best, bad = log[0]["val_mean"], 0
    save(-1)
    for epoch in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(steps):
            b = torch.cat([idx3[torch.randint(len(idx3), (n3,), generator=gen)],
                           idx4[torch.randint(len(idx4), (a.batch - n3,), generator=gen)]])
            batch = take(tr, b.to(a.device))
            batch["cond"] = cond.draw(batch, gen)
            batch = mirror(batch, gen)
            loss, _ = stage1_loss(model(batch), batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        row = validate({"epoch": epoch, "train_loss": tot / steps, "lr": sched.get_last_lr()[0],
                        "seconds": time.time() - t0})
        log.append(row)
        pd.DataFrame(log).to_csv(out / "log.csv", index=False)
        print(" ".join(f"{k}={v:.4g}" for k, v in row.items()), flush=True)
        save(epoch, "last.pt")
        if row["val_mean"] < best:
            best, bad = row["val_mean"], 0
            save(epoch)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {epoch}", flush=True)
                break

    ck = torch.load(out / "best.pt", map_location=a.device)
    model.load_state_dict(ck["model"])
    pd.set_option("display.width", 200)
    tabs = []
    for part, ds in vsets.items():
        tab = table(ds, {"start checkpoint": rollout(ref, vas[part]), "fine-tuned": rollout(model, vas[part])})
        tabs.append(tab.assign(part=part))
        print(f"\nbest epoch {ck['epoch']}, {part} ({len(ds):,} starts):")
        print(tab[(tab.targets == "all") & (tab.players == "outfield")].round(2).to_string(index=False))
    pd.concat(tabs).to_csv(out / "val_table.csv", index=False)


if __name__ == "__main__":
    main()
