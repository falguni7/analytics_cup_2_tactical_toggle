"""Team shape measures (outfield players, from our goal; we defend the left, x < 0).

  back-five width   y-spread of the 5 deepest outfield players
  back-line count   outfield players within 5 m of the deepest one
  last-line height  deepest outfield player, metres from our goal line
  compactness       mean distance of the outfield players to their centre
  deep-line count   players in the deepest of three lines: the outfield x values
                    are split into back / middle / front groups by the split with
                    the least within-group variance (back 3-6, middle >= 2,
                    front >= 1 players), so wing-backs a few metres higher than
                    the centre-backs still count as defenders
  deep-line width   y-spread of that deepest line

All are unchanged by the order of the outfield players, so they work on the
unordered output of the start model.
"""

from __future__ import annotations

import numpy as np

MEASURES = ("back-five width", "back-line count", "last-line height", "compactness", "deep-line count", "deep-line width")
_SPLITS = [(i, j) for i in range(3, 7) for j in range(i + 2, 10)]   # back = [:i], middle = [i:j], front = [j:]


def shape_measures(team: np.ndarray, pitch_length: np.ndarray | float) -> dict[str, np.ndarray]:
    """team [..., 11, 2] (keeper first), pitch_length broadcastable to team.shape[:-2]."""
    p = np.asarray(team)[..., 1:, :]
    x, y = p[..., 0], p[..., 1]
    order = np.argsort(x, axis=-1)
    y5 = np.take_along_axis(y, order[..., :5], axis=-1)
    last = x.min(-1)
    return {"back-five width": y5.max(-1) - y5.min(-1),
            "back-line count": (x < last[..., None] + 5.0).sum(-1).astype(float),
            "last-line height": last + np.asarray(pitch_length) / 2,
            "compactness": np.linalg.norm(p - p.mean(-2, keepdims=True), axis=-1).mean(-1),
            **deep_line(x, y, order)}


def deep_line(x: np.ndarray, y: np.ndarray, order: np.ndarray) -> dict[str, np.ndarray]:
    """Deepest of three lines by the least-variance split of the sorted outfield x (see module doc)."""
    xs = np.take_along_axis(x, order, axis=-1)
    c1 = np.concatenate([np.zeros_like(xs[..., :1]), np.cumsum(xs, -1)], -1)
    c2 = np.concatenate([np.zeros_like(xs[..., :1]), np.cumsum(xs ** 2, -1)], -1)

    def sse(a, b):
        return c2[..., b] - c2[..., a] - (c1[..., b] - c1[..., a]) ** 2 / (b - a)

    n = xs.shape[-1]
    cost = np.stack([sse(0, i) + sse(i, j) + sse(j, n) for i, j in _SPLITS], -1)
    count = np.array([i for i, _ in _SPLITS])[cost.argmin(-1)]
    ys = np.take_along_axis(y, order, axis=-1)
    back = np.arange(n) < count[..., None]
    width = np.where(back, ys, -np.inf).max(-1) - np.where(back, ys, np.inf).min(-1)
    return {"deep-line count": count.astype(float), "deep-line width": width}
