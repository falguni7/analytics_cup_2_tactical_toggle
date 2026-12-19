"""Toggle card: what changes for the opponent and for our runners if a side defends in the other system.

Full pipeline (template start model + stage 1 rollout) on one match, per side: K sampled starts with the
side's real template and token, and K with the toggled template (back four -> --toggle-to-b3, back three ->
--toggle-to-b4) and the flipped token. Each is rolled out 10 s by stage 1 against the real (replayed)
opponents and ball. Both versions use the same rollouts for every measure; what really happened is shown for
calibration.

Pitch control (tactical_toggle/pitch_control.py), the opponent's, on frames tracked in reality only:
averaged per start over its tracked frames in a window (1-10 s; with --legs 3 also 10-20 and 20-29.4 s),
the headline, and at single frames (0, 2, 5 and 10 s). Velocities of every version come from its own positions (central differences, the same rule
for real and model; frame 0 uses the forward difference).
  dangerous space        share of the pitch's Expected Threat (xT) the opponent controls
  control: <zone>        mean opponent control over the cells of a zone: box, front of box, wide in our
                         third, behind our last line, our half; "whole pitch" (unweighted) is a footnote
  free receivers         opponents within 35 m of our goal line standing where their team controls > 0.5

Running load per position (template slots; D / M / F for the deep / middle / front line, numbered from the
left). Sampled starts come in slot order and stage 1 keeps every node's identity, so node k is slot k. Real
players get the slot of their team's real template that their settled position (mean over 5-10 s,
relative to the outfield centre; the start frame for spells under 5 s) is matched to. Over the frames
tracked in reality, from positions 0.2 s apart:
  distance               metres per 10 s of defending
  HSR / sprint           metres above 5.5 m/s (19.8 km/h) / 7 m/s (25.2 km/h) per 10 s
  top speed              highest step speed in the spell (m/s)
Stage 1 forecasts a mean path and smooths out bursts: model HSR and sprint run well below reality.

Differences are toggled minus real template, paired per start (mean over its K samples), with a 90%
interval from resampling starts (2000 x); also as a relative change of the mean in percent (change %, same
resampling). Team totals add the two wide defenders' distance (full-backs / wing-backs).

  python -m tactical_toggle.toggle_card --start-run runs/start/<name> --stage1-run runs/stage1/<name>
  python -m tactical_toggle.toggle_card ... --part test        (the held-out test match)
  python -m tactical_toggle.toggle_card ... --legs 3           (whole spells up to 29.4 s, chained)

Longer spells (--legs N > 1): stage 1 rollouts are chained in legs of 9.8 s (tactical_toggle/chain.py), each
leg starting from the previous leg's last predicted frame against that leg's real opponents and ball. Pitch
control is then also given at 15, 20, 25 and 29.4 s (only spells still tracked then), and running load covers
the whole tracked spell, still per 10 s. The output folder gets the suffix _<seconds>s.

Output: reports/toggle_card/<start run>/<part>[_<seconds>s]/ (git-ignored)
  pitch_control_window.csv, pitch_control_window_frames.csv (windows), pitch_control.csv,
  pitch_control_frames.csv (single frames), pitch_control_maps.png, running_load.csv,
  running_load_team.csv, report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.chain import LEG, chained_rollout, start_legs
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.formations import formation_of, system_of
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.evaluate_pipeline import load_stage1, rollout_from
from tactical_toggle.evaluate_start import load_start_model, sample_metres, start_homes
from tactical_toggle.pitch_control import Grid, dangerous_space, pitch_control, velocities, xt_surface
from tactical_toggle.templates import SETTLED, assign, load_templates, slot_names
from tactical_toggle.train_stage1 import Conditioning

OUT_DIR = REPORT_DIR.parent / "toggle_card"
TIMES = {0: 0, 2: 10, 5: 25, 10: 49}                  # seconds -> frame (5 fps)
LONG_TIMES = {15: 74, 20: 98, 25: 123, 29.4: 147}     # chained spells (--legs 3)
WINDOWS = {"1-10 s": (5, 49), "10-20 s": (50, 98), "20-29.4 s": (99, 147)}   # frames, inclusive (5 fps)
FPS, HSR, SPRINT = 5.0, 5.5, 7.0
VERSIONS = ("real", "pipeline, real template", "pipeline, toggled")
BOX_HALF_WIDTH = 20.16


class Spells:
    """Real positions of whole spells for the card (chained rollouts): pos [n, F, 23, 2], fmask [n, F]."""

    def __init__(self, pos, fmask, pitch):
        self.pos, self.fmask, self.pitch = torch.as_tensor(pos), torch.as_tensor(fmask), pitch

    def __len__(self):
        return len(self.pos)


def paired(toggled, template, seed=0):
    """Mean of toggled minus real template per start and its 90% interval from resampling starts."""
    d = np.asarray(toggled - template, dtype=float)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    lo, hi = np.quantile(boot, [0.05, 0.95])
    return {"starts": len(d), "toggled - real template": d.mean(), "90% lo": lo, "90% hi": hi,
            "clear": "yes" if lo > 0 or hi < 0 else ""}


def paired_relative(toggled, template, seed=0):
    """Relative change of the mean, 100 * mean(toggled - template) / mean(template), paired per start, with a
    90% interval from resampling starts (2000 x)."""
    t, b = np.asarray(toggled, dtype=float), np.asarray(template, dtype=float)
    keep = ~(np.isnan(t) | np.isnan(b))
    t, b = t[keep], b[keep]
    idx = np.random.default_rng(seed).integers(0, len(t), (2000, len(t)))
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = 100 * (t[idx] - b[idx]).mean(1) / b[idx].mean(1)
    lo, hi = np.quantile(boot[np.isfinite(boot)], [0.05, 0.95])                 # drops resamples with mean 0
    return {"change %": 100 * (t - b).mean() / b.mean(), "% lo": lo, "% hi": hi,
            "clear %": "yes" if lo > 0 or hi < 0 else ""}


def wide_slots(template):
    """The two outermost deep (D) slots of a template: full-backs or wing-backs."""
    deep = [k for k, s in enumerate(slot_labels(template)) if s.startswith("D")]
    order = np.array(deep)[np.argsort(template[deep, 1])]
    return [order[0], order[-1]]


def slot_labels(template):
    short = {"deep": "D", "middle": "M", "front": "F"}
    return ["GK"] + [short[n.split()[0]] + n.split()[1].split("/")[0] for n in slot_names(template[1:])]


def real_in_slot_order(ds, template):
    """Real positions [n, 1, T, 11, 2] reordered so that node k is slot k of the template."""
    P, fm = ds.pos.numpy()[:, :, :11], ds.fmask.numpy()
    out = np.empty_like(P)
    for i in range(len(P)):
        ok = [t for t in SETTLED if fm[i, t]]
        X = P[i, ok].mean(0) if ok else P[i, 0]
        slots = assign((X[1:] - X[1:].mean(0))[None], template[1:])[0]
        out[i][:, 0] = P[i][:, 0]
        out[i][:, 1 + slots] = P[i][:, 1:]
    return out[:, None]


def frame_measures(f, ok, pos, other, tp, vel, k, L, W, grid, device):
    """Opponent pitch-control measures at frame f for the starts ok (tracked at f), averaged over the K
    samples: DataFrame indexed by start, and the mean control map."""
    P = grid.points
    rr = (ok[:, None] * k + np.arange(k)[None]).ravel()                          # rows of (start, sample)
    st_idx = np.repeat(ok, k)
    opp, ball, dfd = pos[st_idx, f, 11:22], pos[st_idx, f, 22], tp[rr, f]
    p_att = pitch_control(opp, other[st_idx, f, :11], dfd, vel[rr, f], ball, grid, dfd_gk=0,
                          device=device, chunk=256)
    inside = grid.inside(L[st_idx], W[st_idx])
    xt = xt_surface(grid, L[st_idx], W[st_idx])
    gx = P[None, :, 0] + L[st_idx, None] / 2                                      # metres from our goal line
    ay = np.abs(P[None, :, 1])
    zones = {"box": (gx <= 16.5) & (ay <= BOX_HALF_WIDTH),
             "front of box": (gx > 16.5) & (gx <= 32) & (ay <= BOX_HALF_WIDTH),
             "wide, our third": (gx <= 35) & (ay > BOX_HALF_WIDTH),
             "behind last line": P[None, :, 0] < dfd[:, 1:, 0].min(1)[:, None],
             "our half": P[None, :, 0] < 0}
    pc = p_att.reshape(len(rr), *grid.shape)
    cx = np.clip(np.searchsorted(grid.xs, opp[..., 0]), 0, len(grid.xs) - 1)
    cy = np.clip(np.searchsorted(grid.ys, opp[..., 1]), 0, len(grid.ys) - 1)
    at_opp = pc[np.arange(len(rr))[:, None], cy, cx]
    m = {"dangerous space": dangerous_space(p_att, xt, inside),
         **{f"control: {z}": (p_att * (zm & inside)).sum(1) / np.maximum((zm & inside).sum(1), 1)
            for z, zm in zones.items()},
         "free receivers": ((at_opp > 0.5) & (opp[..., 0] + L[st_idx, None] / 2 <= 35)).sum(1).astype(float),
         "control: whole pitch": (p_att * inside).sum(1) / inside.sum(1)}
    return pd.DataFrame(m).assign(start=st_idx).groupby("start").mean(), pc.mean(0)


def pitch_control_rows(ds, ours, side, grid, device, times=TIMES, windows=None):
    """ours: version -> [n, K, T, 11, 2]. Per start, measures averaged over the K samples: at each time in
    `times` (one frame), and for each window in `windows` averaged over the start's tracked frames in it.
    Returns (snapshot rows, window rows, maps)."""
    pos, fm = ds.pos.numpy(), ds.fmask.numpy()
    L, W = ds.pitch[:, 0].numpy(), ds.pitch[:, 1].numpy()
    n = len(ds)
    other = velocities(pos[:, :, 11:], fm)                                        # opponents + ball, real
    rows, wrows, maps = [], [], {}
    for name, team_pos in ours.items():
        team_pos = team_pos[:, :, :fm.shape[1]]
        k, T = team_pos.shape[1], team_pos.shape[2]
        tp = team_pos.reshape(n * k, T, 11, 2)
        vel = velocities(tp, np.repeat(fm[:, :T], k, 0))
        args = (pos, other, tp, vel, k, L, W, grid, device)
        for sec, f in times.items():
            ok = np.flatnonzero(fm[:, f])
            if not len(ok):
                continue
            df, maps[(side, name, sec)] = frame_measures(f, ok, *args)
            for s_i, r in df.iterrows():
                rows.append({"side": side, "version": name, "t": sec, "start": int(s_i), **r.to_dict()})
        for label, (lo, hi) in (windows or {}).items():
            if hi >= T:
                continue
            per = []
            for f in range(lo, hi + 1):
                ok = np.flatnonzero(fm[:, f])
                if len(ok):
                    per.append(frame_measures(f, ok, *args)[0])
            if not per:
                continue
            df = pd.concat(per).groupby(level=0).mean()                          # mean over tracked frames
            for s_i, r in df.iterrows():
                wrows.append({"side": side, "version": name, "t": label, "start": int(s_i), **r.to_dict()})
        print(f"{side} pitch control, {name}: done", flush=True)
    return rows, wrows, maps


def load_per_player(team, fm):
    """team [n, K, T, 11, 2], fm [n, T] -> per start, sample and node: distance, HSR, sprint per 10 s, top speed."""
    T = min(team.shape[2], fm.shape[1])
    step = np.linalg.norm(np.diff(team[:, :, :T], axis=2), axis=-1)               # [n, K, T-1, 11]
    ok = (fm[:, 1:T] & fm[:, :T - 1])[:, None, :, None]
    sp = step * FPS
    secs = ok.sum(2) / FPS
    per10 = lambda x: np.where(secs > 0, (x * ok).sum(2) / np.maximum(secs, 1e-6) * 10, np.nan)
    return {"distance": per10(step), "HSR": per10(step * (sp > HSR)), "sprint": per10(step * (sp > SPRINT)),
            "top speed": np.where(ok, sp, 0).max(2)}


def running_load_rows(ds, ours, formations, side, templates):
    """ours: version -> [n, K, T, 11, 2] in slot order of formations[version]."""
    fm = ds.fmask.numpy()
    rows, team_rows, totals = [], [], {}
    for name, pos in ours.items():
        m = load_per_player(pos, fm)
        for k, slot in enumerate(slot_labels(templates[formations[name]])):
            rows.append({"side": side, "version": name, "formation": formations[name], "slot": slot,
                         **{q: float(np.nanmean(v[:, :, k])) for q, v in m.items()}})
        totals[name] = {q: np.nanmean(v[:, :, 1:].max(-1) if q == "top speed" else v[:, :, 1:].sum(-1), 1)
                        for q, v in m.items()}                                     # per start, mean over samples
        totals[name]["wide distance"] = np.nanmean(m["distance"][:, :, wide_slots(templates[formations[name]])], (1, 2))
    for q in ("distance", "HSR", "sprint", "top speed", "wide distance"):
        label = ("distance (wide defenders, mean of the two)" if q == "wide distance"
                 else f"{q} (outfield {'max' if q == 'top speed' else 'sum'})")
        tog, tpl = totals["pipeline, toggled"][q], totals["pipeline, real template"][q]
        team_rows.append({"side": side, "measure": label, **{v: float(np.nanmean(totals[v][q])) for v in VERSIONS},
                          **paired(tog, tpl), **paired_relative(tog, tpl)})
    return rows, team_rows


def summarise_pitch_control(F):
    measures = [c for c in F.columns if c not in ("side", "version", "t", "start")]
    res = []
    for (side, t), g in F.groupby(["side", "t"], sort=False):
        piv = {v: g[g.version == v].set_index("start") for v in VERSIONS}
        for k in measures:
            tog = piv["pipeline, toggled"][k]
            tpl = piv["pipeline, real template"][k].reindex(tog.index)                  # paired per start
            res.append({"side": side, "t (s)": t, "measure": k, **{v: piv[v][k].mean() for v in VERSIONS},
                        **paired(tog, tpl), **paired_relative(tog, tpl)})
    return pd.DataFrame(res)


def plot_maps(maps, sides, grid, title, path, secs=(2, 5, 10)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(sides), 3, figsize=(16, 4.2 * len(sides)), squeeze=False)
    im = None
    for i, side in enumerate(sides):
        for j, sec in enumerate(secs):
            ax = axs[i, j]
            if (side, "pipeline, toggled", sec) not in maps:
                ax.axis("off")
                continue
            d = maps[(side, "pipeline, toggled", sec)] - maps[(side, "pipeline, real template", sec)]
            im = ax.imshow(d, extent=(grid.xs[0] - 1, grid.xs[-1] + 1, grid.ys[0] - 1, grid.ys[-1] + 1),
                           origin="lower", cmap="RdBu_r", vmin=-0.08, vmax=0.08)
            ax.plot([-52.5, 52.5, 52.5, -52.5, -52.5], [-34, -34, 34, 34, -34], c="k", lw=0.6)
            ax.plot([-52.5, -36, -36, -52.5], [-BOX_HALF_WIDTH, -BOX_HALF_WIDTH, BOX_HALF_WIDTH, BOX_HALF_WIDTH],
                    c="k", lw=0.6)
            ax.axvline(0, c="k", lw=0.4)
            ax.set_title(f"{side}, {sec} s", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    if im is not None:
        fig.colorbar(im, ax=axs, fraction=0.015, label="opponent control: toggled minus real template")
    fig.suptitle(f"{title}: where the toggle changes the opponent's pitch control "
                 "(red = opponent gains, blue = we gain); we defend the left goal", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start-run", type=Path, required=True)
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--part", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=10, help="sampled starts per real start")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--toggle-to-b3", default="3-4-3", help="template for toggling back-four sides")
    ap.add_argument("--toggle-to-b4", default="4-4-2", help="template for toggling back-three sides")
    ap.add_argument("--legs", type=int, default=1, help="chained 9.8 s legs of stage 1 (3 = whole spells to 29.4 s)")
    ap.add_argument("--limit", type=int, default=None, help="first N starts per side (debug)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    out = OUT_DIR / a.start_run.name / (a.part if a.legs == 1 else f"{a.part}_{a.legs * LEG / 5:g}s")
    out.mkdir(parents=True, exist_ok=True)

    smodel, ck = load_start_model(a.start_run, a.device)
    if not smodel.homes:
        raise SystemExit("toggle_card needs a template start model (train_start --templates)")
    s1, c1 = load_stage1(a.stage1_run, f"joint_{ck['fold']}", a.device)
    data = StartDataset.from_starts(ck["fold"], parts=("train", a.part))
    train = data.subset(data.windows["part"] == "train")
    c = ck["cond"]
    c2 = Conditioning(train, c["style"], c["context"], a.device, sf.Scaler(**c["scaler"]) if c["scaler"] else None,
                      system=c["system"])
    templates = load_templates(ck["fold"])
    grid = Grid()
    pc_rows, win_rows, maps, load_rows, team_rows = [], [], {}, [], []

    for real_tok in (0.0, 1.0):
        ds = data.subset((data.windows["part"] == a.part) & (system_of(data.windows) == real_tok))
        if a.limit:
            ds = ds.subset(np.arange(len(ds)) < a.limit)
        team, real_f = ds.windows.team.iloc[0], formation_of(ds.windows)[0]
        tog_f = a.toggle_to_b3 if real_tok == 0 else a.toggle_to_b4
        side = f"{team} ({real_f} -> {tog_f})"
        formations = {"real": real_f, "pipeline, real template": real_f, "pipeline, toggled": tog_f}
        legs = start_legs(ds, ck["fold"], a.part, a.legs) if a.legs > 1 else None
        rolled = {}
        for name, tok, form in (("pipeline, real template", real_tok, None), ("pipeline, toggled", 1.0 - real_tok, tog_f)):
            st = torch.as_tensor(sample_metres(smodel, ds, c2, a.device, a.k, a.steps, system=tok,
                                               homes=start_homes(smodel, ck, ds, form)))
            if legs is None:
                rolled[name] = rollout_from(s1, c1, ds, st, tok, a.device)       # [n, K, T, 11, 2]
            else:
                rolled[name], real_pos, fmask = chained_rollout(s1, c1, legs, st, tok, a.device)
        if legs is not None:
            ds = Spells(real_pos, fmask, ds.pitch)
        ours = {"real": real_in_slot_order(ds, templates[real_f]), **rolled}
        times = TIMES if legs is None else {**TIMES, **{s: f for s, f in LONG_TIMES.items() if f < legs.frames}}
        r, w, m = pitch_control_rows(ds, ours, side, grid, a.device, times, WINDOWS)
        pc_rows += r
        win_rows += w
        maps.update(m)
        r, t = running_load_rows(ds, ours, formations, side, templates)
        load_rows += r
        team_rows += t

    F = pd.DataFrame(pc_rows)
    F.to_csv(out / "pitch_control_frames.csv", index=False)
    R = summarise_pitch_control(F)
    R.to_csv(out / "pitch_control.csv", index=False)
    Fw = pd.DataFrame(win_rows)
    Fw.to_csv(out / "pitch_control_window_frames.csv", index=False)
    Rw = summarise_pitch_control(Fw).rename(columns={"t (s)": "window"})
    Rw.to_csv(out / "pitch_control_window.csv", index=False)
    S = pd.DataFrame(load_rows)
    S.to_csv(out / "running_load.csv", index=False)
    Tm = pd.DataFrame(team_rows)
    Tm.to_csv(out / "running_load_team.csv", index=False)

    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 500)
    report = []
    for side in R.side.unique():
        t = R[R.side == side].set_index(["measure", "t (s)"]).drop(columns="side")
        w = Rw[Rw.side == side].set_index(["measure", "window"]).drop(columns="side")
        report.append(f"\n{side}: opponent's pitch control averaged over each window (per start over its tracked "
                      f"frames); toggled minus real template paired per start (90% interval)\n"
                      f"{w.round(3).to_string()}\n")
        report.append(f"\n{side}: opponent's pitch control at single frames; toggled minus real template paired "
                      f"per start (90% interval)\n{t.round(3).to_string()}\n")
        s = S[S.side == side]
        txt = f"\n{side}: running load per position (m per 10 s of defending; top speed m/s)\n"
        for v in VERSIONS:
            b = s[s.version == v].copy()
            b["o"] = b.slot.map(lambda x: ("GDMF".index(x[0]), x[1:]))
            b = b.sort_values("o")
            txt += f"\n  {v} ({b.formation.iloc[0]})\n"
            txt += b.set_index("slot")[["distance", "HSR", "sprint", "top speed"]].round(2).to_string() + "\n"
        t = Tm[Tm.side == side].drop(columns="side").set_index("measure")
        txt += f"\nteam totals, toggled minus real template paired per start (90% interval):\n{t.round(2).to_string()}\n"
        report.append(txt)
    print("".join(report))
    (out / "report.txt").write_text("".join(report))
    plot_maps(maps, list(R.side.unique()), grid, f"{a.start_run.name} + {a.stage1_run.name}",
              out / "pitch_control_maps.png", (2, 5, 10) if a.legs == 1 else (5, 15, max(times)))
    print("saved", out)


if __name__ == "__main__":
    main()
