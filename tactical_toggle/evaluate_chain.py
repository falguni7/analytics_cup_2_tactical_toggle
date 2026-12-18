"""Accuracy of chained stage 1 rollouts (tactical_toggle/chain.py) up to 29.4 s, from real starts.

Real start and formation, validation match 2007721, every spell (its first tracked segment). Error = metres
per player between predicted and real shapes (keeper to keeper, outfield matched) at 2 to 29.4 s, for
  chained        legs chained from the model's own predictions (what the toggle card uses)
  restart real   every leg restarted from the real positions (no chaining drift; not available in a toggle)
  stand still    the real start held
Each time point uses only the spells still tracked then (n given).

  python -m tactical_toggle.evaluate_chain --stage1-run runs/stage1/<name> [--max-s 30 --limit N]

Output: reports/chain/<stage 1 run>/ (git-ignored): errors.csv, report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.chain import chained_rollout, window_legs
from tactical_toggle.data.formations import system_of
from tactical_toggle.data.splits import load_split
from tactical_toggle.data.windows import load_windows
from tactical_toggle.evaluate_pipeline import load_stage1
from tactical_toggle.evaluate_start import set_distance

OUT_DIR = REPORT_DIR.parent / "chain"
FRAMES = [10, 25, 49, 74, 98, 123, 147]          # 5 fps; legs end at 49, 98, 147 (9.8, 19.6, 29.4 s)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--split", default="joint_sydney")
    ap.add_argument("--max-s", type=float, default=30)
    ap.add_argument("--limit", type=int, default=None, help="first N spells per team (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.stage1_run.name
    out.mkdir(parents=True, exist_ok=True)

    model, cond = load_stage1(a.stage1_run, a.split, a.device)
    sp = load_split(a.split)
    ids = set(sp["val_b4"]) | set(sp["val_b3"])
    cat = load_windows()
    first = cat[cat.window_id.isin(ids) & cat.window_id.str.endswith("_g0_w00")].reset_index(drop=True)
    if a.limit:
        first = first.groupby("team_id").head(a.limit).reset_index(drop=True)
    legs = window_legs(first, a.max_s)
    print(len(first), "spells,", sum(len(d) for d in legs.datasets), "legs", flush=True)

    with torch.no_grad():
        chained, real, mask = chained_rollout(model, cond, legs, None, None, a.device)
        restart, _, mask2 = chained_rollout(model, cond, legs, None, None, a.device, restart_real=True)
    real = real[:, :, :11]
    assert (mask == mask2).all()
    team = np.where(system_of(first) == 1, "back three (Mariners)", "back four (Auckland)")
    rows = []
    for side in list(dict.fromkeys(team)) + ["both"]:
        sel = np.ones(len(first), bool) if side == "both" else team == side
        for f in [x for x in FRAMES if x < mask.shape[1]]:
            ok = np.flatnonzero(sel & mask[:, f])
            if len(ok) == 0:
                continue

            def err(P):
                return np.mean([set_distance(P[i], real[i, f]) for i in ok])

            rows.append({"side": side, "time": f"{f / 5:g} s", "spells": len(ok), "chained": err(chained[:, 0, f]),
                         "restart real": err(restart[:, 0, f]), "stand still": err(real[:, 0])})
    R = pd.DataFrame(rows)
    R["chained / stand still"] = R["chained"] / R["stand still"]
    txt = (f"Chained stage 1 rollouts, {a.stage1_run.name}, validation match, real start and formation "
           f"(m per player)\n" + R.round(2).to_string(index=False))
    print(txt)
    (out / "report.txt").write_text(txt + "\n")
    R.to_csv(out / "errors.csv", index=False)


if __name__ == "__main__":
    main()
