"""Spatial binning, severity scoring and countermeasure prioritisation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .classify import CROSSING, LANE_CHANGE, REAR_END, TYPES


def severity_weight(ttc: pd.Series) -> pd.Series:
    """1 per conflict, +1 if TTC < 1.0 s, +1 more if TTC < 0.5 s."""
    return 1 + (ttc < 1.0).astype(int) + (ttc < 0.5).astype(int)


def grid_bins(conflicts: pd.DataFrame, size: float = 5.0) -> pd.DataFrame:
    """Count conflicts in square cells; returns cell centres ranked by severity score."""
    c = conflicts.assign(
        gx=(np.floor(conflicts["x"] / size) + 0.5) * size,
        gy=(np.floor(conflicts["y"] / size) + 0.5) * size,
        score=severity_weight(conflicts["ttc"]),
    )
    out = c.groupby(["gx", "gy"], as_index=False).agg(n=("score", "size"), score=("score", "sum"))
    return out.sort_values(["score", "n"], ascending=False).reset_index(drop=True)


def zone_of(x: float, y: float, box: float = 20.0, near: float = 45.0) -> str:
    """Name a location relative to an intersection centred on (0, 0), +y = north."""
    if abs(x) <= box and abs(y) <= box:
        return f"Box {'N' if y >= 0 else 'S'}{'E' if x >= 0 else 'W'} quadrant"
    if abs(x) > abs(y):
        leg, d = ("East" if x > 0 else "West"), abs(x)
    else:
        leg, d = ("North" if y > 0 else "South"), abs(y)
    return f"{leg} leg, {'stop-bar area' if d <= near else 'upstream'}"


# Reduction factors. "verified" = read from the FHWA Proven Safety Countermeasures
# booklet. They are CRASH reductions used here as a screening proxy for conflicts.
COUNTERMEASURES = {
    "protected_left": dict(
        name="Protected-only left-turn phasing", reduction=0.56, verified=False,
        source="CMF 0.44 as reported by a web-search summary of the CMF Clearinghouse; NOT verified"),
    "yellow": dict(
        name="Retime yellow change interval", reduction=0.11, verified=True,
        source="FHWA PSC: 8-14% total crashes (midpoint used)"),
    "backplates": dict(
        name="Retroreflective signal backplates", reduction=0.15, verified=True,
        source="FHWA PSC: 15% total crashes"),
    "speed": dict(
        name="Speed management (mobile enforcement)", reduction=0.20, verified=True,
        source="FHWA PSC: up to 20% fatal+injury crashes, urban principal arterials"),
    "lane_guidance": dict(
        name="Advance lane-use signs + solid lane lines", reduction=0.15, verified=False,
        source="planning placeholder; no published factor used"),
}


def recommend(zone: str, dominant: str, left_share: float) -> str:
    if dominant == CROSSING:
        return "protected_left" if left_share >= 0.5 else "yellow"
    if dominant == LANE_CHANGE:
        return "lane_guidance"
    if dominant == REAR_END:
        return "speed" if zone.endswith("upstream") else "backplates"
    raise ValueError(dominant)


def prioritise(conflicts: pd.DataFrame, box: float = 20.0, near: float = 45.0) -> pd.DataFrame:
    """Rank zones by severity score and estimate the conflicts each treatment would remove.

    Treatments targeting one manoeuvre (left-turn phasing, lane guidance) are
    applied only to the matching conflicts; the others to all conflicts in the zone.
    """
    c = conflicts.copy()
    c["zone"] = [zone_of(x, y, box, near) for x, y in zip(c["x"], c["y"])]
    c["score"] = severity_weight(c["ttc"])
    left = np.zeros(len(c), dtype=bool)
    for col in ("movement_a", "movement_b"):
        if col in c.columns:
            left |= c[col].to_numpy() == 2  # NGSIM movement code 2 = left turn
    c["left"] = left

    rows = []
    for zone, g in c.groupby("zone"):
        counts = g["conflict_type"].value_counts()
        dominant = max(TYPES, key=lambda k: counts.get(k, 0))
        dom = g[g["conflict_type"] == dominant]
        key = recommend(zone, dominant, float(dom["left"].mean()))
        cm = COUNTERMEASURES[key]
        if key == "protected_left":
            target = int((dom["left"]).sum())
        elif key == "lane_guidance":
            target = len(dom)
        else:
            target = len(g)
        removed = target * cm["reduction"]
        rows.append(dict(
            zone=zone, conflicts=len(g), score=int(g["score"].sum()), dominant=dominant,
            **{t: int(counts.get(t, 0)) for t in TYPES},
            countermeasure=cm["name"], reduction_factor=cm["reduction"], verified=cm["verified"],
            targeted=target, est_removed=round(removed, 1), est_remaining=round(len(g) - removed, 1),
            source=cm["source"]))
    return pd.DataFrame(rows).sort_values(["score", "conflicts"], ascending=False).reset_index(drop=True)
