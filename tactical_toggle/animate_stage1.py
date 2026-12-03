"""GIFs of the stage 1 forecaster on validation windows.

Each GIF shows one window (10 s, 5 fps) in the rotated frame where the
defending team ("ours") defends the left goal:

  red dots         opponents (real, given to the model at every frame)
  white dot        ball (real, given at every frame)
  blue dots        our players, real positions (only frame 0 is given)
  hollow white     our players as the forecaster predicts them
  grey line        real <-> predicted position of the same player (the error)
  trails           last 2 s of real (light blue) and predicted (white dashed) paths

Windows are picked from one validation match: for each team, among the windows
where our players move the most, the ones at a few quantiles of the
forecaster's error (a typical window and a hard one), so the GIFs are neither
cherry-picked best cases nor only failures.

  python -m tactical_toggle.animate_stage1 --run runs/stage1/stage1_5120277 \
      [--match 2007448 --quantiles 0.5 0.9 --window-ids ...]

GIFs go to reports/stage1_gifs/<run>/ (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Arc, Circle, Rectangle

from tactical_toggle.baselines import REPORT_DIR
from tactical_toggle.data.dataset import BALL, OURS, THEIRS, WindowDataset
from tactical_toggle.data.load import load_meta, players, teams
from tactical_toggle.model.forecaster import Forecaster
from tactical_toggle.train_stage1 import rollout, tensors

OUT_DIR = REPORT_DIR.parent / "stage1_gifs"
FPS = 5
TRAIL = 10  # frames (2 s)
BLUE, RED, GREY = "#2b6cb0", "#c53030", "#718096"


def load_model(run: Path, device: str = "cpu") -> Forecaster:
    ck = torch.load(run / "best.pt", map_location=device)
    model = Forecaster(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval()


def draw_pitch(ax, length: float, width: float):
    L, W = length / 2, width / 2
    kw = dict(color="white", lw=1.2, zorder=1)
    ax.add_patch(Rectangle((-L, -W), length, width, fill=False, **kw))
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * L - (s > 0) * 16.5, -20.16), 16.5, 40.32, fill=False, **kw))
        ax.add_patch(Rectangle((s * L - (s > 0) * 5.5, -9.16), 5.5, 18.32, fill=False, **kw))
        ax.add_patch(Rectangle((L if s > 0 else -L - 2, -3.66), 2, 7.32, fill=False, **kw))
        ax.add_patch(Arc((s * (L - 11), 0), 18.3, 18.3, theta1=127 if s > 0 else -53,
                         theta2=233 if s > 0 else 53, **kw))
    ax.set_xlim(-L - 3, L + 3)
    ax.set_ylim(-W - 3, W + 3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_facecolor("#3f7d4e")


def animate(ds: WindowDataset, i: int, pred: np.ndarray, path: Path, info: dict):
    """pred [T, 11, 2] for window i."""
    w = ds.windows.iloc[i]
    nf = int(w["n_frames"])
    real = ds.pos[i, :nf].numpy()
    pred = pred[:nf]
    pitch = ds.pitch[i].numpy()
    nums = info["numbers"]
    pid = ds.pid[i].numpy()

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#3f7d4e")
    draw_pitch(ax, *pitch)
    title = ax.set_title("", color="white", fontsize=11, loc="left")
    links = [ax.plot([], [], color=GREY, lw=1, zorder=2)[0] for _ in range(11)]
    tr_real = [ax.plot([], [], color="#90cdf4", lw=2, alpha=0.9, zorder=2)[0] for _ in range(11)]
    tr_pred = [ax.plot([], [], color="white", lw=1.2, ls="--", alpha=0.7, zorder=2)[0] for _ in range(11)]
    tr_ball = ax.plot([], [], color="white", lw=1, alpha=0.4, zorder=2)[0]
    opp = ax.scatter([], [], s=140, c=RED, edgecolors="white", lw=0.8, zorder=3)
    ours = ax.scatter([], [], s=140, c=BLUE, edgecolors="white", lw=0.8, zorder=4)
    ghost = ax.scatter([], [], s=170, facecolors="none", edgecolors="white", lw=2, zorder=5)
    ball = ax.scatter([], [], s=50, c="white", edgecolors="black", lw=0.8, zorder=6)
    labels = [ax.text(0, 0, nums.get(int(pid[k]), ""), color="white", fontsize=7, ha="center",
                      va="center", zorder=7, fontweight="bold") for k in range(22)]
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=10, label=f"{info['ours']} (real)"),
        plt.Line2D([], [], marker="o", ls="", mfc="none", mec="white", mew=2, ms=11,
                   label=f"{info['ours']} (forecast)"),
        plt.Line2D([], [], marker="o", ls="", color=RED, mec="white", ms=10, label=f"{info['theirs']} (real)"),
        plt.Line2D([], [], marker="o", ls="", color="white", mec="black", ms=7, label="ball"),
    ], loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, labelcolor="white",
        fontsize=9)

    err = np.linalg.norm(pred - real[:, OURS], axis=-1)        # [T, 11]

    def update(t):
        s = slice(max(0, t - TRAIL), t + 1)
        for k in range(11):
            tr_real[k].set_data(real[s, k, 0], real[s, k, 1])
            tr_pred[k].set_data(pred[s, k, 0], pred[s, k, 1])
            links[k].set_data([real[t, k, 0], pred[t, k, 0]], [real[t, k, 1], pred[t, k, 1]])
        tr_ball.set_data(real[s, BALL, 0], real[s, BALL, 1])
        ours.set_offsets(real[t, OURS])
        opp.set_offsets(real[t, THEIRS])
        ghost.set_offsets(pred[t])
        ball.set_offsets(real[t, [BALL]])
        for k in range(22):
            labels[k].set_position(real[t, k])
        minute = w["minute"] + t / FPS / 60
        title.set_text(f"{info['ours']} defending vs {info['theirs']}   ·   match {w['match_id']}, "
                       f"P{w['period']} {int(minute):02d}:{int(minute % 1 * 60):02d}\n"
                       f"t = {t / FPS:4.1f} s   ·   forecast error (outfield mean) {err[t, 1:].mean():4.1f} m"
                       f"   ·   window mean {info['window_err']:.1f} m")
        return []

    anim = FuncAnimation(fig, update, frames=nf, blit=False)
    anim.save(path, writer=PillowWriter(fps=FPS), dpi=80,
              savefig_kwargs={"facecolor": fig.get_facecolor()})
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--match", type=int, default=2007448)
    p.add_argument("--quantiles", type=float, nargs="+", default=[0.5, 0.9])
    p.add_argument("--top-movement", type=float, default=0.25,
                   help="pick from the windows whose outfield players move the most (this share)")
    p.add_argument("--window-ids", nargs="*", default=None, help="animate these windows instead")
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)

    ds = WindowDataset.from_split("stage1", "val")
    keep = (ds.windows["match_id"] == a.match).to_numpy() & ~ds.windows["padded"].to_numpy()
    if a.window_ids:
        keep = ds.windows["window_id"].isin(a.window_ids).to_numpy()
    idx = np.flatnonzero(keep)
    data = {k: v[idx] for k, v in tensors(ds, a.device).items()}
    model = load_model(a.run, a.device)
    pred = rollout(model, data).numpy()                                  # [n, T, 11, 2]
    real = ds.pos[idx][:, :, OURS].numpy()
    err = np.linalg.norm(pred - real, axis=-1)[:, 1:, 1:].mean(axis=(1, 2))   # outfield, frames 1..
    move = np.linalg.norm(real[:, -1, 1:] - real[:, 0, 1:], axis=-1).mean(-1)

    if a.window_ids:
        chosen = list(range(len(idx)))
    else:
        chosen = []
        for team in sorted(ds.windows.loc[idx, "team_id"].unique()):
            t_idx = np.flatnonzero(ds.windows.loc[idx, "team_id"].to_numpy() == team)
            top = t_idx[move[t_idx] >= np.quantile(move[t_idx], 1 - a.top_movement)]
            order = top[np.argsort(err[top])]
            for q in a.quantiles:
                chosen.append(order[min(int(q * len(order)), len(order) - 1)])

    meta = load_meta(a.match if not a.window_ids else int(ds.windows.loc[idx[0], "match_id"]))
    names = teams(meta)
    numbers = {int(r.player_id): str(r.number) for r in players(meta).itertuples()}
    out = OUT_DIR / a.run.name
    out.mkdir(parents=True, exist_ok=True)
    for j in chosen:
        w = ds.windows.iloc[idx[j]]
        info = {"ours": names[w["team_id"]], "theirs": names[w["opponent_id"]], "numbers": numbers,
                "window_err": err[j]}
        q = "" if a.window_ids else f"_err{err[j]:.1f}m"
        path = out / f"{w['window_id']}{q}.gif"
        animate(ds, idx[j], pred[j], path, info)
        print(f"{path}  (window mean error {err[j]:.2f} m, movement {move[j]:.1f} m)", flush=True)


if __name__ == "__main__":
    main()
