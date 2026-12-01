"""Back three vs back four: where the dual-system teams stand while defending.

For each team that played both systems, take only the frames in which it is
defending (phases of play, opponent in possession), rotate them so the team
always defends the left goal, and draw:
  top row     one pitch per match: occupancy heatmap of the whole team (keeper
              included) plus each player's average position, labelled by
              their match.json role (lighter: under 15 min)
  bottom row  the average shape relative to the outfield centre, all of the
              team's matches overlaid (dot = mean offset, ellipse = 1 sd)

Outputs in reports/formation_heatmaps/: one PNG per team and an overview.

  python -m prechecks.formation_heatmaps
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from mplsoccer import Pitch
from scipy.ndimage import gaussian_filter

from tactical_toggle.data.download import PROJECT_ROOT
from tactical_toggle.data.load import (FPS, defends_left, load_meta, load_phases, load_tracking,
                                       players, starting_formation, teams)

OUT_DIR = PROJECT_ROOT / "reports" / "formation_heatmaps"

# team -> matches to compare (back four first)
TEAM_MATCHES = {
    "CC Mariners": [2006363, 1953632],
    "Wellington P FC": [2011166, 1899585, 1927964],
    "Macarthur FC": [1996436, 2006229],
    "Sydney FC": [1996435, 2013725],
}
MIN_DEFENDING_MIN = 10  # players defending less than this are left out

# Reference categorical palette slots 1-3 (dataviz skill); colour follows the formation.
FORMATION_COLORS = {"back four": "#2a78d6", "3-4-3": "#eb6834", "3-5-2": "#1baf7a"}
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#c9c8c3", "#fcfcfb"
HEAT_CMAP = LinearSegmentedColormap.from_list("occupancy", [SURFACE, "#9c9b96", "#2b2b29"])


def defending_positions(match_id: int, team_id: int) -> tuple[pd.DataFrame, dict]:
    """The team's player positions in its defending frames, rotated to defend the left goal."""
    meta = load_meta(match_id)
    frames, pl = load_tracking(match_id)
    ph = load_phases(match_id)
    ph = ph[ph["team_out_of_possession_id"] == team_id]
    defending = np.concatenate([np.arange(s, e) for s, e in zip(ph["frame_start"], ph["frame_end"])])

    roster = players(meta)
    roster = roster[roster["team_id"] == team_id]
    df = pl[pl["frame"].isin(defending) & pl["player_id"].isin(roster["player_id"])].copy()
    df = df.merge(frames[["frame", "period"]], on="frame").merge(
        roster[["player_id", "role", "number", "name"]], on="player_id")

    flip = ~df["period"].map(lambda p: defends_left(meta, team_id, p))
    df.loc[flip, ["x", "y"]] *= -1

    outfield = df[df["role"] != "GK"].groupby("frame")[["x", "y"]].mean()
    df = df.join(outfield.add_suffix("_centre"), on="frame")
    df["dx"], df["dy"] = df["x"] - df["x_centre"], df["y"] - df["y_centre"]

    names = teams(meta)
    info = {
        "match_id": match_id,
        "formation": starting_formation(meta, team_id),
        "opponent": next(n for t, n in names.items() if t != team_id),
        "minutes": len(defending) / FPS / 60,
        "pitch": (meta["pitch_length"], meta["pitch_width"]),
    }
    return df, info


def player_means(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["player_id", "role"])
    m = g[["x", "y", "dx", "dy"]].mean()
    m["minutes"] = g.size() / FPS / 60
    m["cov"] = g.apply(lambda d: np.cov(d["dx"], d["dy"]), include_groups=False)
    return m[m["minutes"] >= MIN_DEFENDING_MIN].reset_index()


def draw_pitch_panel(ax, df: pd.DataFrame, means: pd.DataFrame, info: dict, team: str):
    length, width = info["pitch"]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=length, pitch_width=width,
                  pitch_color=SURFACE, line_color=TEXT_2, linewidth=1, line_zorder=2)
    pitch.draw(ax=ax)
    stats = pitch.bin_statistic(df["x"], df["y"], statistic="count", bins=(length // 2, width // 2))
    stats["statistic"] = gaussian_filter(stats["statistic"], 1.0)
    pitch.heatmap(stats, ax=ax, cmap=HEAT_CMAP, zorder=1)
    color = FORMATION_COLORS[info["formation"]]
    for r in means.itertuples():
        alpha = 1.0 if r.minutes >= 15 else 0.55
        ax.scatter(r.x, r.y, s=330, color=color, edgecolor=SURFACE, linewidth=1.5,
                   alpha=alpha, zorder=3)
        ax.text(r.x, r.y, r.role, ha="center", va="center", fontsize=6.5, color="white",
                fontweight="bold", zorder=4)
    ax.set_title(f"{team} · {info['formation']} · v {info['opponent']} ({info['match_id']})\n"
                 f"{info['minutes']:.0f} min defending · defends the left goal",
                 fontsize=10, color=TEXT, loc="left")


def draw_shape_panel(ax, runs: list[tuple[pd.DataFrame, dict]], title: str):
    """Average shape around the outfield centre, all matches overlaid."""
    for means, info in runs:
        color = FORMATION_COLORS[info["formation"]]
        for r in means.itertuples():
            vals, vecs = np.linalg.eigh(r.cov)
            angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
            w, h = 2 * np.sqrt(vals[::-1])
            ax.add_patch(Ellipse((r.dx, r.dy), w, h, angle=angle, facecolor=color, alpha=0.10,
                                 edgecolor=color, linewidth=1))
            ax.scatter(r.dx, r.dy, s=230, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=3)
            ax.text(r.dx, r.dy, r.role, ha="center", va="center", fontsize=6, color="white",
                    fontweight="bold", zorder=4)
    ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.8, zorder=0)
    ax.set_aspect("equal")
    ax.set_xlim(-48, 32)
    ax.set_ylim(-34, 34)
    ax.set_facecolor(SURFACE)
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.set_xlabel("metres from outfield centre (own goal ←   → opponent goal)", color=TEXT_2, fontsize=8)
    ax.set_ylabel("metres across", color=TEXT_2, fontsize=8)
    handles = [plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=FORMATION_COLORS[i["formation"]],
                          label=f"{i['formation']} ({i['match_id']}, v {i['opponent']})") for _, i in runs]
    ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper right")
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    shapes = {}
    for team, match_list in TEAM_MATCHES.items():
        team_id = next(t for t, n in teams(load_meta(match_list[0])).items() if n == team)
        runs = []
        for mid in match_list:
            df, info = defending_positions(mid, team_id)
            runs.append((df, player_means(df), info))
            print(f"{team:16s} {mid} {info['formation']:9s} {info['minutes']:5.1f} min defending")

        n = len(runs)
        fig = plt.figure(figsize=(6.2 * n, 10.5), facecolor=SURFACE)
        gs = fig.add_gridspec(2, n, height_ratios=[1, 1.25])
        for i, (df, means, info) in enumerate(runs):
            draw_pitch_panel(fig.add_subplot(gs[0, i]), df, means, info, team)
        shape_runs = [(m, i) for _, m, i in runs]
        draw_shape_panel(fig.add_subplot(gs[1, :]), shape_runs,
                         f"{team}: average defending shape around the outfield centre (ellipse = 1 sd)")
        fig.suptitle(f"{team} defending: back four vs back three", x=0.02, ha="left",
                     fontsize=13, color=TEXT)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(OUT_DIR / f"{team.replace(' ', '_')}.png", dpi=140)
        plt.close(fig)
        shapes[team] = shape_runs

    fig, axes = plt.subplots(2, 2, figsize=(16, 13), facecolor=SURFACE)
    for ax, (team, shape_runs) in zip(axes.flat, shapes.items()):
        draw_shape_panel(ax, shape_runs, team)
    fig.suptitle("Average defending shape: back four (blue) vs back three (orange 3-4-3, green 3-5-2)",
                 x=0.02, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "overview_shapes.png", dpi=140)
    plt.close(fig)
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
