"""Full pipeline on the validation match: stage 2 start (sampled) + stage 1 rollout, both system tokens.

For every start of the validation match: K starts sampled from the start
model with token 0 and with token 1, each rolled out 10 s by the joint stage 1
model with the same token, against the real opponents and ball (replayed).
Sampled starts replace our team at frame 0, which is all stage 1 reads of our
team; their detected flags are set to 1 (treated as known positions). Our
outfield players are unordered, so accuracy is the set distance per frame
(keeper to keeper, outfield matched by the Hungarian algorithm, m per player).

  P1  accuracy over time, per side: stage 1 from the real start (the best the
      pipeline can do), pipeline with the real token, pipeline with the
      flipped token
  P2  shape measures over time, per side: real, pipeline token 0 / token 1,
      and the toggle gap (token 1 minus token 0)
  P3  the real gap of the same team for scale: the validation back-three
      team's back three (this match) minus its back four (its back-four
      matches, in training: real data used as a yardstick only)

  python -m tactical_toggle.evaluate_pipeline --start-run runs/start/<name> --stage1-run runs/stage1/<name>

Tables go to reports/pipeline/<start run>/ (git-ignored). Validation only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.splits import JOINT_VAL_B3_TEAM, load_split
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.data.windows import load_windows
from tactical_toggle.evaluate_start import load_start_model, sample_metres, set_distance, start_homes
from tactical_toggle.model.forecaster import Forecaster
from tactical_toggle.shape import MEASURES, shape_measures
from tactical_toggle.train_stage1 import Conditioning, rollout, system_of, tensors

OUT_DIR = REPORT_DIR.parent / "pipeline"
TIMES = {"0 s": 0, "1 s": 5, "2 s": 10, "3 s": 15, "5 s": 25, "10 s": 49}


def load_stage1(run: Path, split: str, device) -> tuple[Forecaster, Conditioning]:
    ck = torch.load(run / "best.pt", map_location=device)
    m = Forecaster(**ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    c = ck["cond"]
    ids = load_split(split)["train"]                      # style source: the stage 1 training windows
    src = SimpleNamespace(windows=load_windows().set_index("window_id").loc[ids].reset_index())
    cond = Conditioning(src, c["style"], c["context"], device, sf.Scaler(**c["scaler"]) if c["scaler"] else None, system=c.get("system", False))
    return m.eval(), cond


def rollout_from(model, cond, ds: StartDataset, starts: torch.Tensor | None, token: float, device) -> np.ndarray:
    """Stage 1 rollouts [n, K, T, 11, 2] (metres) from starts [n, K, 11, 2] (None = the real start, K = 1)."""
    base = {**tensors(ds, device), **cond.data(ds, system=token)}
    K = 1 if starts is None else starts.shape[1]
    data = {k: v.repeat_interleave(K, 0) for k, v in base.items()}
    if starts is not None:
        pos, det = data["pos"].clone(), data["detected"].clone()
        pos[:, 0, :11] = starts.reshape(-1, 11, 2).to(device)
        det[:, 0, :11] = True
        data.update(pos=pos, detected=det)
    out = rollout(model, data).numpy()
    return out.reshape(len(ds), K, *out.shape[1:])


def frame_error(pred: np.ndarray, ds: StartDataset) -> dict:
    """Mean set distance per time to the real team (frames that exist only)."""
    real, fm = ds.pos[:, :, :11].numpy(), ds.fmask.numpy()
    res = {}
    for t, f in TIMES.items():
        ok = np.flatnonzero(fm[:, f])
        res[t] = float(np.mean([set_distance(pred[i, k, f], real[i, f]) for i in ok for k in range(pred.shape[1])]))
    return res


def shape_by_time(team: np.ndarray, ds: StartDataset) -> dict[str, dict]:
    """team [n, K, T, 11, 2] -> {measure: {time: mean over existing frames and samples}}."""
    fm, L = ds.fmask.numpy(), ds.pitch[:, 0].numpy()
    out = {k: {} for k in MEASURES}
    for t, f in TIMES.items():
        ok = fm[:, f]
        m = shape_measures(team[ok, :, f], L[ok, None])
        for k in MEASURES:
            out[k][t] = float(m[k].mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start-run", type=Path, required=True)
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--k", type=int, default=10, help="sampled starts per real start")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--toggle-to-b3", default="3-4-3", help="template for toggling back-four sides (homes models)")
    ap.add_argument("--toggle-to-b4", default="4-4-2", help="template for toggling back-three sides (homes models)")
    ap.add_argument("--limit", type=int, default=None, help="first N starts per side (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.start_run.name
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    smodel, ck = load_start_model(a.start_run, a.device)
    s1, c1 = load_stage1(a.stage1_run, f"joint_{ck['fold']}", a.device)
    data = StartDataset.from_starts(ck["fold"], parts=("train", "val"))
    train = data.subset(data.windows["part"] == "train")
    c = ck["cond"]
    c2 = Conditioning(train, c["style"], c["context"], a.device, sf.Scaler(**c["scaler"]) if c["scaler"] else None, system=c["system"])
    report, p1, p2 = [], [], []

    def show(title, df, name):
        df.to_csv(out / f"{name}.csv")
        txt = f"\n{title}\n{df.round(2).to_string()}"
        print(txt, flush=True)
        report.append(txt)

    for side, real_tok in (("back four", 0.0), ("back three", 1.0)):
        ds = data.subset((data.windows["part"] == "val") & (system_of(data.windows) == real_tok))
        if a.limit:
            ds = ds.subset(np.arange(len(ds)) < a.limit)
        roll = {"stage 1 from the real start": rollout_from(s1, c1, ds, None, real_tok, a.device)}
        for tok in (0.0, 1.0):
            form = None if tok == real_tok else (a.toggle_to_b3 if real_tok == 0 else a.toggle_to_b4)
            st = torch.as_tensor(sample_metres(smodel, ds, c2, a.device, a.k, a.steps, system=tok,
                                               homes=start_homes(smodel, ck, ds, form)))
            roll[f"pipeline, token {int(tok)}"] = rollout_from(s1, c1, ds, st, tok, a.device)
        real_name, flip_name = f"pipeline, token {int(real_tok)}", f"pipeline, token {int(1 - real_tok)}"
        for name in ("stage 1 from the real start", real_name, flip_name):
            label = name + (" (real token)" if name == real_name else " (flipped)" if name == flip_name else "")
            p1.append({"side": side, "model": label, **frame_error(roll[name], ds)})
        real = shape_by_time(ds.pos[:, None, :, :11].numpy(), ds)
        t0, t1 = shape_by_time(roll["pipeline, token 0"], ds), shape_by_time(roll["pipeline, token 1"], ds)
        for k in MEASURES:
            p2 += [{"side": side, "measure": k, "shapes": "real", **real[k]},
                   {"side": side, "measure": k, "shapes": "token 0", **t0[k]},
                   {"side": side, "measure": k, "shapes": "token 1", **t1[k]},
                   {"side": side, "measure": k, "shapes": "toggle gap (1 - 0)",
                    **{t: t1[k][t] - t0[k][t] for t in TIMES}}]

    show("P1  accuracy over time (set distance, m per player)", pd.DataFrame(p1).set_index(["side", "model"]), "P1_error")
    show("P2  shape measures over time; toggle gap = token 1 minus token 0",
         pd.DataFrame(p2).set_index(["side", "measure", "shapes"]), "P2_shape")

    # P3: the validation back-three team's real gap (back three in this match minus its back-four matches), for scale
    w = data.windows
    team = (w["team_id"] == JOINT_VAL_B3_TEAM).to_numpy()
    mac = {"b3": data.subset(team & (w["part"] == "val").to_numpy() & (system_of(w) == 1.0)),
           "b4": data.subset(team & (system_of(w) == 0.0))}
    rs = {s: shape_by_time(d.pos[:, None, :, :11].numpy(), d) for s, d in mac.items()}
    p3 = [{"measure": k, "starts b3 / b4": f"{len(mac['b3'])} / {len(mac['b4'])}",
           **{t: rs["b3"][k][t] - rs["b4"][k][t] for t in TIMES}} for k in MEASURES]
    show("P3  real gap of the same team: its back three (validation) minus its back four (for scale)",
         pd.DataFrame(p3).set_index("measure"), "P3_real_gap")
    (out / "report.txt").write_text("\n".join(report))


if __name__ == "__main__":
    main()
