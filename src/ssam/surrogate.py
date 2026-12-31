"""TTC and PET from trajectories.

TTC: both vehicles are oriented rectangles moving at constant velocity; a swept
separating-axis test gives the exact time of first overlap.
PET: footprints are rasterised; PET is the shortest time between one vehicle
leaving a cell and the other entering it, near the conflict location.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .classify import REAR_END, classify


@dataclass(frozen=True)
class Thresholds:
    ttc_conflict: float = 1.5  # s, SSAM default
    pet_conflict: float = 5.0  # s, SSAM default
    ttc_record: float = 4.0  # s, keep encounters up to this for distributions
    search_radius: float = 40.0  # m
    cell: float = 0.6  # m, PET raster


def ttc_obb(p1, h1, v1, l1, w1, p2, h2, v2, l2, w2):
    """Time to first overlap of moving rectangles (inf = no collision course).

    All arguments are arrays: positions/headings/velocities (n, 2), sizes (n,).
    """
    n1 = np.stack([-h1[:, 1], h1[:, 0]], 1)
    n2 = np.stack([-h2[:, 1], h2[:, 0]], 1)
    d, dv = p2 - p1, v2 - v1
    enter = np.zeros(len(d))
    leave = np.full(len(d), np.inf)
    for axis in (h1, n1, h2, n2):
        dist = (d * axis).sum(1)
        vel = (dv * axis).sum(1)
        reach = (
            l1 / 2 * np.abs((h1 * axis).sum(1))
            + w1 / 2 * np.abs((n1 * axis).sum(1))
            + l2 / 2 * np.abs((h2 * axis).sum(1))
            + w2 / 2 * np.abs((n2 * axis).sum(1))
        )
        still = np.abs(vel) < 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (-reach - dist) / vel
            b = (reach - dist) / vel
        lo = np.where(still, np.where(np.abs(dist) <= reach, -np.inf, np.inf), np.minimum(a, b))
        hi = np.where(still, np.where(np.abs(dist) <= reach, np.inf, -np.inf), np.maximum(a, b))
        enter = np.maximum(enter, lo)
        leave = np.minimum(leave, hi)
    return np.where(enter <= leave, enter, np.inf)


def candidate_frames(traj: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    """All (pair, frame) rows with TTC <= th.ttc_record."""
    pos = traj[["x", "y"]].to_numpy()
    head = traj[["hx", "hy"]].to_numpy()
    vel = head * traj["speed"].to_numpy()[:, None]
    length, width = traj["length"].to_numpy(), traj["width"].to_numpy()

    pairs = []
    for idx in traj.groupby("t", sort=True).indices.values():
        if len(idx) < 2:
            continue
        near = cKDTree(pos[idx]).query_pairs(th.search_radius, output_type="ndarray")
        if len(near):
            pairs.append(idx[near])
    if not pairs:
        return pd.DataFrame(columns=["i", "j", "a", "b", "t", "ttc"])
    pairs = np.concatenate(pairs)
    track = traj["track"].to_numpy()
    swap = track[pairs[:, 0]] > track[pairs[:, 1]]
    pairs[swap] = pairs[swap][:, ::-1]
    i, j = pairs[:, 0], pairs[:, 1]
    ttc = ttc_obb(pos[i], head[i], vel[i], length[i], width[i], pos[j], head[j], vel[j], length[j], width[j])
    keep = ttc <= th.ttc_record
    i, j = i[keep], j[keep]
    return pd.DataFrame(
        {"i": i, "j": j, "a": track[i], "b": track[j], "t": traj["t"].to_numpy()[i], "ttc": ttc[keep]}
    )


def _footprint_cells(rows: np.ndarray, cell: float) -> tuple:
    """rows: (t, x, y, hx, hy, length, width). Returns (cell_keys, first_t, last_t)."""
    step = cell * 0.75
    nu = int(rows[:, 5].max() / step) + 2
    nv = int(rows[:, 6].max() / step) + 2
    u, v = np.meshgrid(np.linspace(-0.5, 0.5, nu), np.linspace(-0.5, 0.5, nv))
    u, v = u.ravel()[None, :], v.ravel()[None, :]
    t, x, y, hx, hy, length, width = (rows[:, k][:, None] for k in range(7))
    cx = np.floor((x + u * length * hx - v * width * hy) / cell).astype(np.int64)
    cy = np.floor((y + u * length * hy + v * width * hx) / cell).astype(np.int64)
    keys = (cx * 1_000_003 + cy).ravel()
    times = np.broadcast_to(t, cx.shape).ravel()  # rows are time-ordered
    uniq, first = np.unique(keys, return_index=True)
    _, last = np.unique(keys[::-1], return_index=True)
    return uniq, times[first], times[len(keys) - 1 - last]


def pet_at(rows_a: np.ndarray, rows_b: np.ndarray, centre, th: Thresholds, window=10.0, radius=12.0) -> float:
    """Post-encroachment time near `centre` (nan if neither follows the other within `window`)."""
    ta, x, y = centre

    def clip(rows):
        m = (np.abs(rows[:, 0] - ta) <= window) & (np.hypot(rows[:, 1] - x, rows[:, 2] - y) <= radius)
        return rows[m]

    ra, rb = clip(rows_a), clip(rows_b)
    if not len(ra) or not len(rb):
        return float("nan")
    ka, a0, a1 = _footprint_cells(ra, th.cell)
    kb, b0, b1 = _footprint_cells(rb, th.cell)
    _, ia, ib = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
    gaps = np.concatenate([b0[ib] - a1[ia], a0[ia] - b1[ib]])
    gaps = gaps[gaps > 0]
    return float(gaps.min()) if len(gaps) else float("nan")


def detect_conflicts(traj: pd.DataFrame, th: Thresholds = Thresholds()) -> pd.DataFrame:
    """One row per encounter (contiguous frames of a vehicle pair with TTC <= ttc_record)."""
    cand = candidate_frames(traj, th)
    cols = ["t", "a", "b", "x", "y", "ttc", "pet", "angle", "conflict_type", "max_speed",
            "delta_v", "movement_a", "movement_b", "is_conflict"]
    if cand.empty:
        out = pd.DataFrame(columns=cols)
        out.attrs["n_overlap_excluded"] = 0
        return out

    cand = cand.sort_values(["a", "b", "t"], kind="stable")
    new = (cand["a"] != cand["a"].shift()) | (cand["b"] != cand["b"].shift()) | (cand["t"].diff() > 1.0)
    cand["episode"] = new.cumsum()

    arr = traj[["t", "x", "y", "hx", "hy", "length", "width"]].to_numpy(float)
    tracks = traj.groupby("track", sort=False).indices
    speed = traj["speed"].to_numpy()
    lane = traj["lane"].to_numpy()
    move = traj["movement"].to_numpy()

    records, overlaps = [], 0
    for _, ep in cand.groupby("episode", sort=False):
        # Footprints already overlapping (TTC = 0) means a tracking error or
        # a collision; SSAM drops these and so do we, but we count them.
        if ep["ttc"].min() <= 1e-9:
            overlaps += 1
            continue
        k = ep.loc[ep["ttc"].idxmin()]
        i, j, ttc, t = int(k["i"]), int(k["j"]), float(k["ttc"]), float(k["t"])
        a, b = int(k["a"]), int(k["b"])
        vi = arr[i, 3:5] * speed[i]
        vj = arr[j, 3:5] * speed[j]
        # Conflict location: midway between the two projected positions at impact.
        x, y = (arr[i, 1:3] + vi * ttc + arr[j, 1:3] + vj * ttc) / 2
        angle = float(np.degrees(np.arccos(np.clip(arr[i, 3:5] @ arr[j, 3:5], -1, 1))))

        lanes = []
        for tr in (a, b):
            rows = tracks[tr]
            m = np.abs(arr[rows, 0] - t) <= 2.0
            lanes.append([v for v in lane[rows][m] if v > 0])
        changed = any(len(set(s)) > 1 for s in lanes)
        same = bool(lanes[0]) and bool(lanes[1]) and set(lanes[0]) == set(lanes[1]) and len(set(lanes[0])) == 1
        ctype = classify(angle, same_lane=same, changed_lane=changed)

        pet = pet_at(arr[tracks[a]], arr[tracks[b]], (t, x, y), th)
        both = np.concatenate([tracks[a], tracks[b]])
        both = both[np.abs(arr[both, 0] - t) <= 1.0]

        # A queued follower may never reach the leader's position, so PET is
        # censored; the same-lane geometry makes TTC alone reliable there.
        pet_ok = pet <= th.pet_conflict or (np.isnan(pet) and ctype == REAR_END and same)
        records.append(
            (t, a, b, float(x), float(y), ttc, pet, angle, ctype, float(speed[both].max()),
             float(np.linalg.norm(vi - vj) / 2), move[i], move[j],
             bool(ttc <= th.ttc_conflict and pet_ok))
        )
    out = pd.DataFrame(records, columns=cols)
    out.attrs["n_overlap_excluded"] = overlaps
    return out
