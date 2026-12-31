"""Conflict diagram and rank-change figures, in the style of ssam.figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from ssam.figures import GRID, INK, MUTED, STYLE, _save, _titles
from ssam.hotspots import grid_bins


def fig_diagram(c, backgrounds, path, label):
    """For each corridor, the intersection with most conflicts. Marker area follows Delta-V."""
    fig = plt.figure(figsize=(12, 7.6))
    for k, (site, (positions, mid)) in enumerate(backgrounds.items()):
        ax = fig.add_axes([0.03 + 0.49 * k, 0.12, 0.45, 0.70])
        i = int(c[c["site"] == site]["intersection"].value_counts().idxmax())
        g = c[(c["site"] == site) & (c["intersection"] == i)]
        ext = 80.0
        p = positions - mid.loc[i].to_numpy()
        p = p[(np.abs(p) <= ext).all(axis=1)]
        ax.plot(p[:, 0], p[:, 1], ",", color="#b9b8b2", zorder=0, rasterized=True)
        for ctype, (color, marker, _) in STYLE.items():
            h = g[g["conflict_type"] == ctype]
            ax.scatter(h["rx"], h["ry"], s=12 + 30 * h["delta_v_0"], c=color, marker=marker,
                       ec="#FFFFFF", lw=0.6, alpha=0.85, zorder=3)
        rel = g.assign(x=g["rx"], y=g["ry"])
        severe = rel.assign(w=rel["delta_v_0"] ** 2)
        cell = severe.assign(gx=np.floor(severe.x / 5) * 5, gy=np.floor(severe.y / 5) * 5) \
            .groupby(["gx", "gy"])["w"].sum().idxmax()
        first = grid_bins(rel).iloc[0]
        for x, y, ls, col in ((first.gx - 2.5, first.gy - 2.5, "-", INK), (*cell, "--", "#a01e4d")):
            ax.add_patch(Rectangle((x, y), 5, 5, fill=False, ec=col, lw=2, ls=ls, zorder=5))
        ax.plot([-ext + 6, -ext + 36], [-ext + 8] * 2, color=INK, lw=2)
        ax.text(-ext + 21, -ext + 11, "30 m", ha="center", fontsize=9)
        ax.set_xlim(-ext, ext)
        ax.set_ylim(-ext, ext)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{site}, intersection {i} ({len(g)} conflicts)", fontsize=12)
    handles = [Line2D([], [], ls="", marker=m, mfc=col, mec="#FFFFFF", ms=11, label=name)
               for col, m, name in STYLE.values()]
    handles += [Line2D([], [], color=INK, lw=2, label="hot spot, TTC only"),
                Line2D([], [], color="#a01e4d", lw=2, ls="--", label="hot spot, Delta-V squared")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.05), fontsize=10)
    _titles(fig, "Intersection conflict diagrams",
            "Conflicts at projected impact point; larger marker = higher Delta-V. Grey = observed vehicle positions", label)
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
