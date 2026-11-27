"""Defending segments audit: how much defending data each team-match gives us.

Uses only phases of play and match metadata (no tracking). For every team-match:
defending phases (opponent in possession), defending spells (back-to-back phases
of one opponent possession merged), their durations, the split by block type, and
how many training windows they yield. Short phases are kept and shown in full.

Outputs in reports/audit/:
  defending_phases.csv        one row per defending phase
  defending_spells.csv        one row per defending spell
  team_match_summary.csv      one row per team-match
  figures/*.png               duration histograms and per-team-match totals

  python -m tactical_toggle.audit.defending_segments [--window 4 --stride 1]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tactical_toggle.data.download import PROJECT_ROOT, match_ids
from tactical_toggle.data.load import load_meta, load_phases, starting_formation, teams

OUT_DIR = PROJECT_ROOT / "reports" / "audit"
DUAL_SYSTEM_TEAMS = ["CC Mariners", "Wellington P FC", "Macarthur FC", "Sydney FC"]

# Reference categorical palette, slots 1-2 (dataviz skill).
GROUP_COLORS = {"back four": "#2a78d6", "back three": "#eb6834"}
TEXT, TEXT_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


# --------------------------------------------------------------------------- tables


def defending_phases() -> pd.DataFrame:
    rows = []
    for mid in match_ids():
        meta = load_meta(mid)
        names = teams(meta)
        ph = load_phases(mid)
        ph = ph.assign(
            match_id=mid,
            team_id=ph["team_out_of_possession_id"],
            team=ph["team_out_of_possession_id"].map(names),
            opponent=ph["team_in_possession_id"].map(names),
            formation=ph["team_out_of_possession_id"].map(
                {t: starting_formation(meta, t) for t in names}),
            phase_type=ph["team_out_of_possession_phase_type"],
            duration_s=(ph["frame_end"] - ph["frame_start"]) / 10,
        )
        rows.append(ph[["match_id", "team_id", "team", "opponent", "formation", "period",
                        "frame_start", "frame_end", "duration_s", "phase_type"]])
    df = pd.concat(rows, ignore_index=True)
    df["group"] = np.where(df["formation"] == "back four", "back four", "back three")
    return df.sort_values(["match_id", "frame_start"], ignore_index=True)


def defending_spells(phases: pd.DataFrame) -> pd.DataFrame:
    """Merge back-to-back phases in which the same team keeps defending."""
    p = phases.sort_values(["match_id", "frame_start"])
    prev = p.groupby("match_id").shift()
    new_spell = (
        (p["team_id"] != prev["team_id"])
        | (p["period"] != prev["period"])
        | (p["frame_start"] != prev["frame_end"])
    )
    p = p.assign(spell=new_spell.cumsum())
    spells = p.groupby("spell").agg(
        match_id=("match_id", "first"), team_id=("team_id", "first"), team=("team", "first"),
        opponent=("opponent", "first"), formation=("formation", "first"), group=("group", "first"),
        period=("period", "first"), frame_start=("frame_start", "first"),
        frame_end=("frame_end", "last"), n_phases=("phase_type", "size"),
        phase_types=("phase_type", lambda s: " > ".join(s)),
    )
    spells["duration_s"] = (spells["frame_end"] - spells["frame_start"]) / 10
    return spells.reset_index(drop=True)


def n_windows(duration_s: pd.Series, window_s: float, stride_s: float) -> pd.Series:
    """Overlapping windows of `window_s` at `stride_s` that fit inside each duration."""
    return np.floor((duration_s - window_s) / stride_s + 1e-9).add(1).clip(lower=0).astype(int)


def team_match_summary(phases: pd.DataFrame, spells: pd.DataFrame,
                       window_s: float, stride_s: float) -> pd.DataFrame:
    keys = ["match_id", "team", "opponent", "formation", "group"]
    sp = spells.assign(
        windows_overlapping=n_windows(spells["duration_s"], window_s, stride_s),
        windows_independent=np.floor(spells["duration_s"] / window_s).astype(int),
        short=spells["duration_s"] < window_s,
    )
    s = sp.groupby(keys).agg(
        defending_min=("duration_s", lambda d: d.sum() / 60),
        n_spells=("duration_s", "size"),
        median_spell_s=("duration_s", "median"),
        n_spells_short=("short", "sum"),
        min_in_short_spells=("duration_s", lambda d: d[d < window_s].sum() / 60),
        windows_independent=("windows_independent", "sum"),
        windows_overlapping=("windows_overlapping", "sum"),
    )
    ph = phases.groupby(keys).agg(n_phases=("duration_s", "size"),
                                  median_phase_s=("duration_s", "median"))
    by_type = (phases.pivot_table(index=keys, columns="phase_type", values="duration_s",
                                  aggfunc="sum", fill_value=0) / 60).add_prefix("min_")
    return ph.join(s).join(by_type).reset_index().round(2)


# --------------------------------------------------------------------------- figures


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)


def _window_line(ax, window_s):
    ax.axvline(window_s, color=TEXT_2, linewidth=1, linestyle="--")
    ax.text(window_s, ax.get_ylim()[1], f" {window_s:g} s window", color=TEXT_2,
            fontsize=8, va="top")


def duration_histograms(df: pd.DataFrame, what: str, window_s: float, path: Path,
                        max_s: float = 60, bin_s: float = 1):
    """One panel per formation group: counts of durations, everything beyond max_s in the last bin."""
    bins = np.arange(0, max_s + bin_s, bin_s)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, facecolor=SURFACE)
    for ax, group in zip(axes, ["back four", "back three"]):
        d = df.loc[df["group"] == group, "duration_s"]
        n_tm = df.loc[df["group"] == group, ["match_id", "team"]].drop_duplicates().shape[0]
        ax.hist(d.clip(upper=max_s - 1e-6), bins=bins, color=GROUP_COLORS[group],
                edgecolor=SURFACE, linewidth=1)
        _style(ax)
        ax.set_ylabel(f"{what}s", color=TEXT_2, fontsize=9)
        ax.set_title(
            f"{group}: {len(d):,} {what}s in {n_tm} team-matches · median {d.median():.1f} s · "
            f"{(d < window_s).mean():.0%} shorter than {window_s:g} s · "
            f"{d.sum() / 60:.0f} min in total",
            loc="left", fontsize=10, color=TEXT)
        _window_line(ax, window_s)
    axes[-1].set_xlabel(f"{what} duration (s); last bin = {max_s:g} s or longer",
                        color=TEXT_2, fontsize=9)
    fig.suptitle(f"Defending {what} durations", x=0.06, ha="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def phase_type_histograms(phases: pd.DataFrame, window_s: float, path: Path,
                          max_s: float = 40, bin_s: float = 1):
    """Small multiples by phase type; share of each group's phases, so groups compare directly."""
    order = phases["phase_type"].value_counts().index
    bins = np.arange(0, max_s + bin_s, bin_s)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, facecolor=SURFACE)
    for ax, ptype in zip(axes.flat, order):
        for group in ["back four", "back three"]:
            d = phases.loc[(phases["phase_type"] == ptype) & (phases["group"] == group), "duration_s"]
            n_group = (phases["group"] == group).sum()
            ax.hist(d.clip(upper=max_s - 1e-6), bins=bins, histtype="step", linewidth=2,
                    color=GROUP_COLORS[group], weights=np.full(len(d), 100 / n_group),
                    label=f"{group} (n={len(d)})")
        _style(ax)
        ax.set_title(ptype.replace("_", " "), loc="left", fontsize=10, color=TEXT)
        ax.legend(fontsize=8, frameon=False, labelcolor=TEXT_2)
        _window_line(ax, window_s)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of the group's phases", color=TEXT_2, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(f"duration (s); last bin = {max_s:g} s+", color=TEXT_2, fontsize=9)
    fig.suptitle("Defending phase durations by block type", x=0.04, ha="left",
                 color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def team_match_bars(summary: pd.DataFrame, path: Path):
    """Defending minutes and overlapping windows per team-match, coloured by formation group."""
    s = summary.sort_values(["group", "defending_min"], ascending=[False, True]).reset_index(drop=True)
    labels = [f"{r.team} v {r.opponent} ({r.match_id}, {r.formation})" for r in s.itertuples()]
    colors = s["group"].map(GROUP_COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 11), sharey=True, facecolor=SURFACE)
    for ax, col, title in [(axes[0], "defending_min", "Defending minutes"),
                           (axes[1], "windows_overlapping", "Training windows (overlapping)")]:
        ax.barh(range(len(s)), s[col], color=colors, height=0.7, edgecolor=SURFACE)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        for i, v in enumerate(s[col]):
            ax.text(v, i, f" {v:,.0f}", va="center", fontsize=7, color=TEXT_2)
    axes[0].set_yticks(range(len(s)), labels, fontsize=8)
    fig.suptitle("Per team-match: defending team v opponent (match id, defending team's formation)",
                 x=0.02, ha="left", color=TEXT_2, fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    axes[1].legend(handles, GROUP_COLORS.keys(), frameon=False, loc="lower right",
                   labelcolor=TEXT_2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--window", type=float, default=4.0, help="window length in seconds")
    p.add_argument("--stride", type=float, default=1.0, help="stride between windows in seconds")
    args = p.parse_args(argv)

    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    phases = defending_phases()
    spells = defending_spells(phases)
    summary = team_match_summary(phases, spells, args.window, args.stride)
    phases.to_csv(OUT_DIR / "defending_phases.csv", index=False)
    spells.to_csv(OUT_DIR / "defending_spells.csv", index=False)
    summary.to_csv(OUT_DIR / "team_match_summary.csv", index=False)

    duration_histograms(phases, "phase", args.window, fig_dir / "phase_durations.png")
    duration_histograms(spells, "spell", args.window, fig_dir / "spell_durations.png")
    phase_type_histograms(phases, args.window, fig_dir / "phase_durations_by_type.png")
    team_match_bars(summary, fig_dir / "team_match_totals.png")

    cols = ["defending_min", "n_phases", "n_spells", "n_spells_short",
            "min_in_short_spells", "windows_independent", "windows_overlapping"]
    pd.set_option("display.width", 200)
    print(f"window {args.window:g} s, stride {args.stride:g} s\n")
    print("By formation:")
    print(summary.groupby("formation")[cols].sum().round(1).assign(
        team_matches=summary.groupby("formation").size()).to_string(), "\n")
    print("Dual-system teams:")
    dual = summary[summary["team"].isin(DUAL_SYSTEM_TEAMS)]
    print(dual.sort_values(["team", "group"])[["team", "match_id", "formation"] + cols]
          .to_string(index=False), "\n")
    print(f"wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
