"""Conflict diagram and rank-change figures, in the style of ssam.figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ssam.figures import GRID, INK, MUTED, ROAD, STYLE, _save, _titles
from ssam.hotspots import grid_bins


# intersections whose side streets carry enough recorded traffic to show all four legs
SHOWN = {"Lankershim": 2, "Peachtree": 1}


def fig_diagram(c, backgrounds, path, label, ext=50.0):
    """Four-leg conflict diagrams. Pavement is drawn from observed positions; marker area follows Delta-V."""
    fig = plt.figure(figsize=(12, 7.8))
    for k, (site, (positions, mid)) in enumerate(backgrounds.items()):
        ax = fig.add_axes([0.02 + 0.50 * k, 0.12, 0.46, 0.71])
        i = SHOWN[site]
        g = c[(c["site"] == site) & (c["intersection"] == i)]
        p = positions - mid.loc[i].to_numpy()
        p = p[(np.abs(p) <= ext + 3).all(axis=1)]
        ax.scatter(p[:, 0], p[:, 1], s=55, c=ROAD, lw=0, zorder=0, rasterized=True)
        ax.scatter(p[::2, 0], p[::2, 1], s=0.4, c="#b9b8b2", lw=0, zorder=1, rasterized=True)
        seen = g[(g["rx"].abs() <= ext) & (g["ry"].abs() <= ext)]
        for ctype, (color, marker, _) in STYLE.items():
            h = seen[seen["conflict_type"] == ctype]
            ax.scatter(h["rx"], h["ry"], s=14 + 22 * h["delta_v_0"], c=color, marker=marker,
                       ec="#FFFFFF", lw=0.6, alpha=0.9, zorder=3)
        rel = g.assign(x=g["rx"], y=g["ry"])
        rel = rel[(rel.x.abs() <= ext) & (rel.y.abs() <= ext)]
        first = grid_bins(rel).iloc[0]
        severe = rel.assign(w=rel["delta_v_0"] ** 2, gx=np.floor(rel.x / 5) * 5, gy=np.floor(rel.y / 5) * 5)
        cell = severe.groupby(["gx", "gy"])["w"].sum().idxmax()
        for x, y, ls, col in ((first.gx - 2.5, first.gy - 2.5, "-", INK), (*cell, "--", "#a01e4d")):
            ax.add_patch(Rectangle((x, y), 5, 5, fill=False, ec=col, lw=2, ls=ls, zorder=5))
        for txt, x, y in (("N", 0, ext - 3), ("S", 0, -ext + 3), ("E", ext - 3, 0), ("W", -ext + 3, 0)):
            ax.text(x, y, txt, ha="center", va="center", fontsize=12, fontweight="bold", color=MUTED,
                    bbox=dict(boxstyle="circle", fc="#FFFFFF", ec=GRID), zorder=6)
        ax.plot([-ext + 3, -ext + 18], [-ext + 4] * 2, color=INK, lw=2)
        ax.text(-ext + 10.5, -ext + 5.5, "15 m", ha="center", fontsize=9)
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{site}, intersection {i}: {len(seen)} of {len(g)} conflicts in view", fontsize=12)
    handles = [Line2D([], [], ls="", marker=m, mfc=col, mec="#FFFFFF", ms=11, label=name)
               for col, m, name in STYLE.values()]
    handles += [Line2D([], [], color=INK, lw=2, label="hot spot, TTC only"),
                Line2D([], [], color="#a01e4d", lw=2, ls="--", label="hot spot, Delta-V squared")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.05), fontsize=10)
    _titles(fig, "Intersection conflict diagrams",
            "Conflicts at projected impact point; larger marker = higher Delta-V. "
            "Side streets were recorded only near the junction", label)
    _save(fig, path)


def fig_ranks(ranks, path, label, top=6):
    names = list(ranks)
    zones = list(ranks["TTC only"].index[:top])
    zones += [z for z in ranks["k=2, no braking"].index[:top] if z not in zones]
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_axes([0.07, 0.12, 0.60, 0.72])
    colours = plt.get_cmap("tab20")
    for n, z in enumerate(zones):
        ax.plot(range(len(names)), [ranks[s].loc[z, "rank"] for s in names], marker="o",
                color=colours(n), lw=1.6, label=z)
    ax.set_xticks(range(len(names)), names, fontsize=9)
    ax.set_ylabel("Zone rank (1 = highest priority, log scale)")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 3, 5, 10, 20, 40], ["1", "2", "3", "5", "10", "20", "40"])
    ax.invert_yaxis()
    ax.grid(color=GRID, lw=0.7)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    _titles(fig, "Does severity change where to act first?",
            f"Leading {top} zones under TTC only and under Delta-V squared, followed across scoring rules", label)
    _save(fig, path)
