"""The three report figures (300 DPI, white background)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from .classify import CROSSING, LANE_CHANGE, REAR_END
from .hotspots import grid_bins

INK, MUTED, GRID, ROAD = "#0b0b0b", "#5f5e5a", "#e4e3df", "#f0efec"
STYLE = {  # colour-blind-safe hues, each also with its own marker shape
    REAR_END: ("#2a78d6", "o", "Rear-end"),
    LANE_CHANGE: ("#eda100", "^", "Lane-change"),
    CROSSING: ("#d6336c", "X", "Crossing"),
}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11, "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF", "axes.edgecolor": "#b5b4ae", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def _titles(fig, title, subtitle, note):
    fig.text(0.04, 0.965, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.04, 0.920, subtitle, fontsize=11, color=MUTED, va="top")
    fig.text(0.04, 0.018, note, fontsize=8.5, color=MUTED)


def _save(fig, path):
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _schematic(ax, ext: float):
    """Road layout of the synthetic benchmark intersection."""
    half, box = 36 * 0.3048, 56 * 0.3048
    ax.add_patch(Rectangle((-half, -ext), 2 * half, 2 * ext, color=ROAD, zorder=0))
    ax.add_patch(Rectangle((-ext, -half), 2 * ext, 2 * half, color=ROAD, zorder=0))
    lane = 12 * 0.3048
    for sign in (-1, 1):
        for a, b in ((box, ext), (-ext, -box)):
            for k in (0, 1, 2):
                kw = dict(color="#8a8984" if k == 0 else "#c9c8c2", lw=1.6 if k == 0 else 0.9,
                          ls="-" if k == 0 else (0, (6, 5)), zorder=1)
                ax.plot([sign * k * lane] * 2, [a, b], **kw)
                ax.plot([a, b], [sign * k * lane] * 2, **kw)
    # stop bars (right-hand traffic)
    for xs, ys in (([0, half], [-box, -box]), ([-half, 0], [box, box]),
                   ([-box, -box], [-half, 0]), ([box, box], [0, half])):
        ax.plot(xs, ys, color="#8a8984", lw=2.2, zorder=1)


def fig_hotspots(conflicts: pd.DataFrame, path, label: str, background: np.ndarray | None = None):
    fig = plt.figure(figsize=(9, 10))
    ax = fig.add_axes([0.04, 0.10, 0.92, 0.77])
    if background is None:
        ext = 85.0
        _schematic(ax, ext)
    else:  # external data: draw the observed vehicle positions, never an assumed layout
        ax.plot(background[:, 0], background[:, 1], ",", color="#c9c8c2", zorder=0, rasterized=True)
        ext = float(np.ceil(np.abs(conflicts[["x", "y"]].to_numpy()).max() + 15))

    # hot-spot labels go in the empty corner quadrants, ordered so leaders never cross
    top3 = grid_bins(conflicts).head(3).assign(rank=[1, 2, 3][: len(grid_bins(conflicts).head(3))])
    used: dict = {}
    for cell in top3.sort_values("gx", key=abs).itertuples():
        quad = (1 if cell.gx >= 0 else -1, 1 if cell.gy >= 0 else -1)
        k = used[quad] = used.get(quad, -1) + 1
        ax.add_patch(Rectangle((cell.gx - 2.5, cell.gy - 2.5), 5, 5, fill=False, ec=INK, lw=1.6, zorder=4))
        ax.annotate(f"Hot spot {cell.rank}: {int(cell.n)} conflicts, score {int(cell.score)}", (cell.gx, cell.gy - 2.5 * -quad[1]),
                    (quad[0] * ext * (0.46 + 0.22 * k), quad[1] * ext * (0.56 - 0.23 * k)), ha="center", fontsize=11,
                    fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.3", fc="#FFFFFF", ec=GRID),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.9))

    for ctype in (REAR_END, LANE_CHANGE, CROSSING):
        g = conflicts[conflicts["conflict_type"] == ctype]
        color, marker, _ = STYLE[ctype]
        size = np.where(g["ttc"] < 1.0, 85, 38)
        ax.scatter(g["x"], g["y"], s=size, c=color, marker=marker, ec="#FFFFFF", lw=0.8, alpha=0.92, zorder=3)

    for txt, x, y in (("N", 0, ext - 4), ("S", 0, -ext + 4), ("E", ext - 4, 0), ("W", -ext + 4, 0)):
        ax.text(x, y, txt, ha="center", va="center", fontsize=13, fontweight="bold", color=MUTED,
                bbox=dict(boxstyle="circle", fc="#FFFFFF", ec=GRID), zorder=5)
    ax.plot([-ext + 6, -ext + 36], [-ext + 8] * 2, color=INK, lw=2)
    ax.text(-ext + 21, -ext + 10.5, "30 m", ha="center", fontsize=9)
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_aspect("equal")
    ax.axis("off")

    handles = [Line2D([], [], ls="", marker=m, mfc=c, mec="#FFFFFF", ms=11,
                      label=f"{name} ({(conflicts['conflict_type'] == k).sum()})")
               for k, (c, m, name) in STYLE.items()]
    handles.append(Line2D([], [], ls="", marker="o", mfc="none", mec=MUTED, ms=13, label="larger = TTC < 1.0 s"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.045),
               fontsize=10, handletextpad=0.3, columnspacing=1.4)
    _titles(fig, "Intersection conflict diagram",
            f"{len(conflicts)} surrogate-safety conflicts (TTC \u2264 1.5 s, PET \u2264 5 s where observed), "
            "at projected impact point", label)
    _save(fig, path)


def fig_ttc_pet(events: pd.DataFrame, path, label: str):
    e = events.dropna(subset=["pet"])
    e = e[(e["pet"] <= 8) & (e["ttc"] <= 4)]
    censored = int(events.loc[events["is_conflict"], "pet"].isna().sum())
    fig = plt.figure(figsize=(9, 8.4))
    ax = fig.add_axes([0.09, 0.09, 0.70, 0.62])
    top = fig.add_axes([0.09, 0.72, 0.70, 0.11], sharex=ax)
    side = fig.add_axes([0.80, 0.09, 0.14, 0.62], sharey=ax)
    ax.add_patch(Rectangle((0, 0), 1.5, 5, color="#fbe9ee", zorder=0))
    ax.axvline(1.5, color=INK, lw=1.2, ls="--")
    ax.axhline(5, color=INK, lw=1.2, ls="--")
    tag = dict(boxstyle="square,pad=0.2", fc="#FFFFFF", ec="none")
    ax.text(1.55, 7.6, "TTC = 1.5 s", fontsize=11, bbox=tag, zorder=5)
    ax.text(3.95, 5.12, "PET = 5 s", fontsize=11, ha="right", bbox=tag, zorder=5)
    ax.text(0.06, 4.7, "Conflict region", fontsize=11, fontweight="bold", color="#a01e4d", zorder=6,
            bbox=dict(boxstyle="square,pad=0.2", fc="#FFFFFF", ec="none"))
    rng = np.random.default_rng(0)  # sub-frame jitter only, to separate 0.1 s ties
    for ctype, (color, marker, name) in STYLE.items():
        g = e[e["conflict_type"] == ctype]
        ax.scatter(g["ttc"], g["pet"] + rng.uniform(-0.04, 0.04, len(g)), s=24, c=color, marker=marker,
                   ec="#FFFFFF", lw=0.4, alpha=0.85, label=name)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 8)
    ax.set_xlabel("Minimum time-to-collision, TTC (s)")
    ax.set_ylabel("Post-encroachment time, PET (s)")
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, framealpha=1.0, edgecolor=GRID, markerscale=1.5).set_zorder(6)
    top.hist(e["ttc"], bins=np.arange(0, 4.01, 0.25), color="#8a8984", ec="#FFFFFF")
    side.hist(e["pet"], bins=np.arange(0, 8.01, 0.5), color="#8a8984", ec="#FFFFFF", orientation="horizontal")
    top.set_ylabel("count", fontsize=9)
    side.set_xlabel("count", fontsize=9)
    top.yaxis.set_major_locator(plt.MaxNLocator(3))
    side.xaxis.set_major_locator(plt.MaxNLocator(3))
    side.tick_params(axis="x", labelsize=9)
    plt.setp(top.get_xticklabels(), visible=False)
    plt.setp(side.get_yticklabels(), visible=False)
    _titles(fig, "How close were the near-misses?",
            f"TTC vs. PET for {len(e)} vehicle encounters (TTC \u2264 4 s, PET \u2264 8 s)",
            f"{label}. {censored} rear-end conflicts with unobserved PET are not plotted.")
    _save(fig, path)


def fig_countermeasures(ranking: pd.DataFrame, path, label: str, top: int = 8):
    r = ranking.head(top).iloc[::-1].reset_index(drop=True)
    fig = plt.figure(figsize=(10, 7.6))
    ax = fig.add_axes([0.36, 0.14, 0.60, 0.70])
    y = np.arange(len(r))
    ax.barh(y, r["est_remaining"], color="#a9a8a2", height=0.55, ec="#FFFFFF", lw=1.2)
    for i, row in r.iterrows():
        ax.barh(i, row.est_removed, left=row.est_remaining, height=0.55, lw=1.2,
                color="#2a78d6" if row.verified else "#FFFFFF",
                ec="#FFFFFF" if row.verified else "#2a78d6", hatch=None if row.verified else "////")
        ax.text(row.conflicts + r["conflicts"].max() * 0.012, i,
                f"{row.conflicts}  \u2192  {row.est_remaining:.0f}", va="center", fontsize=10)
        ax.text(0, i + 0.40, row.countermeasure, va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, [f"{len(r) - i}. {z}" for i, z in enumerate(r["zone"])])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(0, r["conflicts"].max() * 1.14)
    ax.set_ylim(-0.5, len(r) - 0.3)
    ax.set_xlabel("Conflicts in the analysis period")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color="#a9a8a2", label="Estimated remaining"),
                       Patch(color="#2a78d6", label="Estimated removed (published factor)"),
                       Patch(fc="#FFFFFF", ec="#2a78d6", hatch="////", label="Removed (unverified assumption)")],
              frameon=False, loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=3, fontsize=9)
    _titles(fig, "Where to act first",
            "Locations ranked by TTC-weighted conflicts, with a screening-level treatment estimate",
            f"{label}. Factors are crash-reduction values applied to conflicts; not a benefit forecast.")
    _save(fig, path)
