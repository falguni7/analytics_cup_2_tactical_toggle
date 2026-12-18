"""Average defending shape over whole spells: real tracking vs the pipeline, in the real and the toggled system.

Does a toggled team defend in the other system's shape? Per side of the match, spells chained to 29.4 s as in
the toggle card (--legs 3), K sampled starts each. Each frame is centred on the outfield centroid (players
1-10), so the average is the team's shape, not where on the pitch it defended; we defend the left goal.
Averaged per template slot over all tracked frames, spells and samples, in time bins. Real tracking is put in
slot order of the real template (toggle_card.real_in_slot_order).

  depth profile   each deep (D) slot's depth ahead of the deepest D slot, left to right
  comparison      the toggled side's profile against the other side's real tracking in that system (same
                  match): largest per-slot difference, per time bin
  frame level     for back-three shapes (5 D slots: wing-back, CB, middle CB, CB, wing-back by template width):
                  step = middle CB's depth minus the further-forward outer CB's (> 0: ahead of both); shares of
                  frames with step > 0 / 3 / 5 m, and "back four + holding mid": step > 3 m and both
                  wing-backs within 2 m of the outer CBs' mean depth

  python -m tactical_toggle.evaluate_shape --start-run runs/start/<name> --stage1-run runs/stage1/<name> \
      [--part test]

Output: reports/avg_shape/<start run>/<part>/ (git-ignored): avg_shape.csv, frames.csv, comparison.csv,
avg_shape.png, report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.chain import chained_rollout, start_legs
from tactical_toggle.data import style_features as sf
from tactical_toggle.data.formations import formation_of, system_of
from tactical_toggle.data.start_dataset import StartDataset
from tactical_toggle.evaluate_pipeline import load_stage1
from tactical_toggle.evaluate_start import load_start_model, sample_metres, start_homes
from tactical_toggle.templates import load_templates
from tactical_toggle.toggle_card import Spells, real_in_slot_order, slot_labels
from tactical_toggle.train_stage1 import Conditioning

OUT_DIR = REPORT_DIR.parent / "avg_shape"
BINS = {"0-5 s": (0, 25), "5-10 s": (25, 50), "10-29.4 s": (50, 148)}
VERSIONS = ("real tracking", "forecaster, real template", "forecaster, toggled")


def mean_shape(P, fm, lo, hi):
    """P [n, K, T, 11, 2], fm [n, T] -> centred mean shape [11, 2] and frame count over frames lo..hi-1."""
    P, m = P[:, :, lo:hi], fm[:, lo:hi]
    C = P - P[..., 1:, :].mean(-2, keepdims=True)
    w = np.broadcast_to(m[:, None, :, None, None], C.shape).astype(float)
    C = np.where(w > 0, C, 0.0)
    return C.sum((0, 1, 2)) / w.sum((0, 1, 2)), int(m.sum())


def depth_profile(S, labels):
    """Deep slots' depth ahead of the deepest deep slot, ordered left to right (by y): labels, depths."""
    deep = [k for k, s in enumerate(labels) if s.startswith("D")]
    xd = S[deep, 0]
    order = np.argsort(S[deep, 1])
    return [labels[deep[j]] for j in order], (xd - xd.min())[order]


def frame_steps(P, fm, labels, template, team, vname, f):
    """Per-frame middle-CB step for back-three shapes; one row per time bin (none for back fours)."""
    deep = [k for k, s in enumerate(labels) if s.startswith("D")]
    if len(deep) != 5:
        return []
    wl, cl, mid, cr, wr = np.array(deep)[np.argsort(template[deep, 1])]
    x = P[..., 0]                                                           # [n, K, T, 11]
    step = x[..., mid] - np.maximum(x[..., cl], x[..., cr])
    cb = (x[..., cl] + x[..., cr]) / 2
    flat = (np.abs(x[..., wl] - cb) < 2) & (np.abs(x[..., wr] - cb) < 2)
    m = np.broadcast_to(fm[:, None, :], step.shape)
    rows = []
    for b, (lo, hi) in {**BINS, "all": (0, 148)}.items():
        mm = m[:, :, lo:hi]
        st, fl = step[:, :, lo:hi][mm], flat[:, :, lo:hi][mm]
        rows.append({"team": team, "version": vname, "formation": f, "bin": b, "frames": st.size,
                     "median step": np.median(st), "> 0 m": (st > 0).mean(), "> 3 m": (st > 3).mean(),
                     "> 5 m": (st > 5).mean(), "back four + holding mid": ((st > 3) & fl).mean()})
    return rows


def plot(sides, templates, part, k, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(len(sides) * len(BINS), 3, figsize=(15, 4.1 * len(sides) * len(BINS)))
    for si, (team, _, _, shapes) in enumerate(sides):
        for bi, b in enumerate(BINS):
            for vi, vname in enumerate(VERSIONS):
                ax = axs[si * len(BINS) + bi, vi]
                S, labels, f, nf = shapes[vname, b]
                T = templates[f] - templates[f][1:].mean(0)
                ax.scatter(T[:, 0], T[:, 1], s=260, facecolors="none", edgecolors="#999999", lw=1.2, zorder=2)
                col = ["#1f4e9c" if s.startswith("D") else "#6b9bd1" if s.startswith("M") else "#c53030"
                       for s in labels]
                col[0] = "#333333"
                ax.scatter(S[:, 0], S[:, 1], s=200, c=col, edgecolors="white", lw=1.2, zorder=3)
                for j in range(11):
                    ax.annotate(labels[j], S[j], xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7)
                deep = [j for j, s in enumerate(labels) if s.startswith("D")]
                dl = S[deep][np.argsort(S[deep, 1])]
                ax.plot(dl[:, 0], dl[:, 1], color="#f6c90e", lw=2.5, zorder=1)
                ax.axvline(S[deep, 0].min(), color="#bbbbbb", lw=0.8, ls="--", zorder=0)
                ax.set_xlim(-40, 30)
                ax.set_ylim(-34, 34)
                ax.set_aspect("equal")
                ax.grid(alpha=0.2)
                ax.set_title(f"{team}, {vname} ({f})\n{b}, {nf} frames", fontsize=10)
    fig.suptitle(f"Average defending shape, centred on the outfield players; we defend the left goal. Grey rings: "
                 f"template. Yellow: deep slots. {part} match, spells chained to 29.4 s, K={k}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start-run", type=Path, required=True)
    ap.add_argument("--stage1-run", type=Path, required=True)
    ap.add_argument("--part", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=10, help="sampled starts per real start")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--legs", type=int, default=3)
    ap.add_argument("--toggle-to-b3", default="3-4-3")
    ap.add_argument("--toggle-to-b4", default="4-4-2")
    ap.add_argument("--limit", type=int, default=None, help="first N starts per side (debug)")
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
    templates = load_templates(ck["fold"])

    rows, frame_rows, sides, report = [], [], [], []
    for real_tok in (0.0, 1.0):
        ds = data.subset((data.windows["part"] == a.part) & (system_of(data.windows) == real_tok))
        if a.limit:
            ds = ds.subset(np.arange(len(ds)) < a.limit)
        team, real_f = ds.windows.team.iloc[0], formation_of(ds.windows)[0]
        tog_f = a.toggle_to_b3 if real_tok == 0 else a.toggle_to_b4
        legs = start_legs(ds, ck["fold"], a.part, a.legs)
        ours = {}
        with torch.no_grad():
            for name, tok, form in ((VERSIONS[1], real_tok, None), (VERSIONS[2], 1.0 - real_tok, tog_f)):
                st = torch.as_tensor(sample_metres(smodel, ds, c2, a.device, a.k, a.steps, system=tok,
                                                   homes=start_homes(smodel, ck, ds, form)))
                ours[name], real_pos, fmask = chained_rollout(s1, c1, legs, st, tok, a.device)
        sp = Spells(real_pos, fmask, ds.pitch)
        versions = {VERSIONS[0]: (real_in_slot_order(sp, templates[real_f]), real_f),
                    VERSIONS[1]: (ours[VERSIONS[1]], real_f), VERSIONS[2]: (ours[VERSIONS[2]], tog_f)}
        fm = np.asarray(fmask, dtype=bool)
        shapes = {}
        for vname, (P, f) in versions.items():
            P = np.asarray(P, dtype=float)
            labels = slot_labels(templates[f])
            frame_rows += frame_steps(P, fm, labels, templates[f], team, vname, f)
            for b, (lo, hi) in BINS.items():
                S, nf = mean_shape(P, fm, lo, hi)
                shapes[vname, b] = (S, labels, f, nf)
                deep = [j for j, s in enumerate(labels) if s.startswith("D")]
                xd = S[deep, 0]
                for j in range(11):
                    rows.append({"team": team, "version": vname, "formation": f, "bin": b, "frames": nf,
                                 "slot": labels[j], "x": S[j, 0], "y": S[j, 1],
                                 "ahead of deepest D": S[j, 0] - xd.min() if j in deep else np.nan})
                names, depth = depth_profile(S, labels)
                report.append(f"{team:15s} {vname:26s} {f} {b:9s} frames {nf:6d}  deep slots, left to right, "
                              f"ahead of the deepest: " + "  ".join(f"{n} {d:4.1f}" for n, d in zip(names, depth)))
                print(report[-1], flush=True)
        sides.append((team, real_f, tog_f, shapes))

    comp = []
    for team, _, tog_f, shapes in sides:
        other = [s for s in sides if s[0] != team and s[1] == tog_f]
        if not other:
            continue
        o_team, _, _, o_shapes = other[0]
        for b in BINS:
            S, labels, _, _ = shapes[VERSIONS[2], b]
            R, r_labels, _, _ = o_shapes[VERSIONS[0], b]
            _, d_tog = depth_profile(S, labels)
            _, d_real = depth_profile(R, r_labels)
            comp.append({"toggled team": team, "system": tog_f, "recorded team": o_team, "bin": b,
                         "toggled profile": " ".join(f"{d:.1f}" for d in d_tog),
                         "recorded profile": " ".join(f"{d:.1f}" for d in d_real),
                         "largest difference (m)": float(np.abs(d_tog - d_real).max())})
    C = pd.DataFrame(comp)
    fr = pd.DataFrame(frame_rows)
    pd.DataFrame(rows).to_csv(out / "avg_shape.csv", index=False)
    fr.to_csv(out / "frames.csv", index=False)
    C.to_csv(out / "comparison.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        txt = "\n".join(report) + (
            "\n\nToggled side vs the other side's recorded shape in that system (deep-slot depth profile, m)\n"
            + C.round(2).to_string(index=False)
            + "\n\nMiddle-CB step per frame (back-three shapes)\n" + fr.round(3).to_string(index=False))
    print(txt[txt.index("\n\n"):], flush=True)
    (out / "report.txt").write_text(f"Average defending shape, {a.start_run.name} + {a.stage1_run.name}, "
                                    f"{a.part} match, K={a.k}\n" + txt + "\n")
    plot(sides, templates, a.part, a.k, out / "avg_shape.png")
    print("saved", out)


if __name__ == "__main__":
    main()
