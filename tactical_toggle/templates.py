"""Formation templates: one average defending shape per named formation, the same for every team.

A template is 11 home positions [keeper, 10 outfield] relative to the team centre (mean of the 10 outfield
players), in m, we defend towards x < 0, left = +y. Built from the TRAINING spell starts of a joint fold
(data/start_dataset.py; validation and test matches are never used):
  - formation per start from data/formations.py (team sheet plus the changes in data/selection.py)
  - settled frames: 5-10 s after the start (every FRAME_STEP-th frame), only tracked frames
  - slots from the tracking data, not the sheet: Hungarian template iteration (each frame's players matched to
    the slots with the least total squared distance, slots re-averaged, repeated), started from several real
    frames, lowest total cost kept
  - symmetric: every frame is also added mirrored in y, and each slot is averaged with its mirror slot
  - keeper: mean x offset from the team centre (y = 0)

Homes of a start (for the stage 2 start model, model/start_flow.py with homes):
  template_homes(formations, templates)    [n, 11, 2] the formation's template in slot order (sampling, toggle)
  matched_homes(ds, formations, templates) [n, 11, 2] aligned with ds's node order (training): each outfield
      player gets the slot his settled position (mean over 5-10 s, relative to the team centre) is matched to;
      spells shorter than 5 s use the start frame

  python -m tactical_toggle.templates [--fold sydney]     writes data/cache/templates/<fold>.npz, reports/templates/<fold>.png
  templates = load_templates("sydney")                    {"4-4-2": array [11, 2], ...}
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tactical_toggle.data.download import PROJECT_ROOT
from tactical_toggle.data.formations import formation_of, is_back_three
from tactical_toggle.data.load import CACHE_ROOT

SETTLED = range(25, 50)          # frames at 5 fps: 5.0-9.8 s after the start
FRAME_STEP = 5
TEMPLATE_DIR = CACHE_ROOT / "templates"
TEMPLATE_VERSION = 2              # 2: keeper slot first


def assign(X: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Slot of each player: X [n, 10, 2], T [10, 2] -> [n, 10] (least total squared distance per frame)."""
    out = np.empty(X.shape[:2], int)
    for i, p in enumerate(X):
        r, c = linear_sum_assignment(((p[:, None] - T[None]) ** 2).sum(-1))
        out[i, r] = c
    return out


def fit_template(X: np.ndarray, iters: int = 15, inits: int = 8, seed: int = 0) -> np.ndarray:
    """Symmetric template [10, 2] from frames X [n, 10, 2] (relative to the team centre)."""
    X = np.concatenate([X, X * [1, -1]])
    rng = np.random.default_rng(seed)
    best = None
    for i0 in rng.choice(len(X), min(inits, len(X)), replace=False):
        T = X[i0].copy()
        for _ in range(iters):
            s = assign(X, T)
            T = np.take_along_axis(X, np.argsort(s, 1)[..., None], 1).mean(0)
        s = assign(X, T)
        cost = ((np.take_along_axis(X, np.argsort(s, 1)[..., None], 1) - T) ** 2).sum()
        if best is None or cost < best[0]:
            best = (cost, T)
    T = best[1]
    mirror = assign((T * [1, -1])[None], T)[0]                  # slot k's mirror image is slot mirror[k]
    return (T + (T * [1, -1])[np.argsort(mirror)]) / 2


def slot_names(T: np.ndarray) -> list[str]:
    """Line (deep / middle / front, least within-line variance) and side (left = +y) of each slot."""
    o = np.argsort(T[:, 0]); xs = T[o, 0]
    best = None
    for i in range(1, 9):
        for j in range(i + 1, 10):
            ss = sum(((p - p.mean()) ** 2).sum() for p in (xs[:i], xs[i:j], xs[j:]))
            if best is None or ss < best[0]:
                best = (ss, i, j)
    _, i, j = best
    names = [""] * 10
    for line, idx in (("deep", o[:i]), ("middle", o[i:j]), ("front", o[j:])):
        for k, s in enumerate(idx[np.argsort(-T[idx, 1])]):
            names[s] = f"{line} {k + 1}/{len(idx)}"
    return names


def build_templates(fold: str = "sydney") -> dict:
    from tactical_toggle.data.start_dataset import StartDataset
    ds = StartDataset.from_starts(fold, parts=("train",))
    w = ds.windows
    form = formation_of(w)
    P, fm = ds.pos.numpy()[:, :, :11], ds.fmask.numpy()
    frames = list(SETTLED)[::FRAME_STEP]
    out = {}
    for f in sorted(set(form)):
        sel = np.flatnonzero(form == f)
        X = [P[i, t] for i in sel for t in frames if fm[i, t]]
        X = np.stack(X) if X else np.zeros((0, 11, 2))
        if len(X) < 20:
            print(f"{f}: only {len(X)} settled frames, skipped")
            continue
        X = X - X[:, 1:].mean(1, keepdims=True)
        keeper = np.array([X[:, 0, 0].mean(), 0.0])
        T = np.concatenate([keeper[None], fit_template(X[:, 1:])])
        tm = w.iloc[sel][["match_id", "team"]].drop_duplicates()
        out[f] = {"template": T, "starts": int(len(sel)), "frames": int(len(X)),
                  "team_matches": [f"{r.team} {r.match_id}" for r in tm.itertuples()]}
        print(f"{f}: {len(sel)} starts, {len(X)} settled frames, from {', '.join(out[f]['team_matches'])}")
    return out


def save_templates(fold: str, templates: dict) -> Path:
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    path = TEMPLATE_DIR / f"{fold}.v{TEMPLATE_VERSION}.npz"
    np.savez(path, **{f: t["template"] for f, t in templates.items()})
    meta = {f: {k: v for k, v in t.items() if k != "template"} for f, t in templates.items()}
    (TEMPLATE_DIR / f"{fold}.v{TEMPLATE_VERSION}.json").write_text(json.dumps(meta, indent=1))
    return path


def load_templates(fold: str = "sydney") -> dict[str, np.ndarray]:
    path = TEMPLATE_DIR / f"{fold}.v{TEMPLATE_VERSION}.npz"
    if not path.exists():
        save_templates(fold, build_templates(fold))
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def template_homes(formations, templates: dict[str, np.ndarray]) -> np.ndarray:
    """[n, 11, 2] each row's formation template in slot order (keeper first)."""
    return np.stack([templates[f] for f in formations]).astype(np.float32)


def matched_homes(ds, formations, templates: dict[str, np.ndarray]) -> np.ndarray:
    """[n, 11, 2] homes aligned with ds's node order: keeper -> keeper slot, each outfield player -> the slot
    of his formation's template that his settled position (start frame for spells under 5 s) is matched to."""
    P, fm = ds.pos.numpy()[:, :, :11], ds.fmask.numpy()
    out = np.empty((len(P), 11, 2), np.float32)
    for i, f in enumerate(formations):
        T = templates[f]
        ok = [t for t in SETTLED if fm[i, t]]
        X = P[i, ok].mean(0) if ok else P[i, 0]
        X = X[1:] - X[1:].mean(0)
        slots = assign(X[None], T[1:])[0]
        out[i, 0] = T[0]
        out[i, 1:] = T[1:][slots]
    return out


def draw(templates: dict, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(templates, key=lambda f: (not is_back_three(f), -templates[f]["starts"]))
    nc = 4; nr = int(np.ceil(len(order) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.6 * nc, 4.8 * nr), squeeze=False)
    for ax, f in zip(axs.flat, order):
        T, info = templates[f]["template"][1:], templates[f]
        names = slot_names(T)
        deep = np.array([n.startswith("deep") for n in names])
        ax.scatter(T[~deep, 0], T[~deep, 1], s=110, c="tab:blue", edgecolors="k", zorder=3)
        ax.scatter(T[deep, 0], T[deep, 1], s=110, c="tab:red", edgecolors="k", zorder=3)
        k = templates[f]["template"][0]
        ax.scatter([k[0]], [k[1]], s=110, c="tab:green", edgecolors="k", zorder=3)
        ax.axvline(0, color="0.9", zorder=0); ax.axhline(0, color="0.9", zorder=0)
        ax.set_xlim(-45, 28); ax.set_ylim(-30, 30); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        tm = info["team_matches"]
        teams = sorted({t.rsplit(" ", 1)[0] for t in tm})
        ax.set_title(f"{f} ({'back three' if is_back_three(f) else 'back four'}): {info['starts']} starts, "
                     f"{len(tm)} team-matches\n" + textwrap.fill(", ".join(teams), 60), fontsize=8)
        ax.text(0, -28.5, f"deep line: {deep.sum()} players, {np.ptp(T[deep, 1]):.1f} m wide", ha="center", fontsize=7, color="0.3")
    for ax in axs.flat[len(order):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fold", default="sydney")
    a = p.parse_args()
    t = build_templates(a.fold)
    path = save_templates(a.fold, t)
    draw(t, PROJECT_ROOT / "reports" / "templates" / f"{a.fold}.png",
         f"Formation templates (fold {a.fold}, training starts): settled shape 5-10 s after the start, relative to the "
         f"team centre, symmetric; deep line in red; we defend the left goal")
    print("saved", path)


if __name__ == "__main__":
    main()
