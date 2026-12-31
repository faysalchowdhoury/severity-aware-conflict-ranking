"""Loaders. Everything downstream is SI (m, s, m/s); NGSIM inputs are in feet."""
from __future__ import annotations

import numpy as np
import pandas as pd

FT = 0.3048
REQUIRED = ["vehicle_id", "local_x", "local_y", "v_length", "v_width", "v_vel"]


def load_ngsim(path, location: str | None = None, smooth: int = 0) -> pd.DataFrame:
    """Read an NGSIM-format trajectory CSV (US DOT dataset 8ect-6jqj).

    Column names are matched case-insensitively. Returns one row per vehicle per
    frame with vehicle *centre* position, unit heading and SI units.
    ``smooth`` is an optional centred moving-average window (frames) for noisy data.
    """
    df = pd.read_csv(path, thousands=",", low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    if location is not None:
        if "location" not in df.columns:
            raise ValueError(f"--location given but {path} has no 'location' column")
        df = df[df["location"].str.lower() == location.lower()]
    missing = [c for c in REQUIRED if c not in df.columns]
    if "global_time" not in df.columns and "frame_id" not in df.columns:
        missing.append("global_time or frame_id")
    if missing:
        raise ValueError(f"missing NGSIM columns: {missing}")
    return prepare(df, smooth=smooth)


def prepare(df: pd.DataFrame, smooth: int = 0) -> pd.DataFrame:
    df = df.copy()
    if "location" in df.columns and df["location"].nunique() > 1:
        raise ValueError("several locations in one file; pass location=...")
    if "global_time" in df.columns:  # epoch milliseconds, unambiguous across periods
        t = df["global_time"].astype("int64") / 1000.0
    else:
        t = df["frame_id"].astype("int64") / 10.0
    df["t"] = (t - t.min()).round(1)
    df = df.drop_duplicates(["vehicle_id", "t"]).sort_values(["vehicle_id", "t"]).reset_index(drop=True)

    # NGSIM re-uses vehicle IDs across recording periods: split tracks at time gaps.
    new = (df["vehicle_id"] != df["vehicle_id"].shift()) | (df["t"].diff() > 1.0)
    df["track"] = new.cumsum() - 1
    g = df.groupby("track", sort=False)

    x, y = df["local_x"] * FT, df["local_y"] * FT
    if smooth > 1:
        x = x.groupby(df["track"]).transform(lambda s: s.rolling(smooth, 1, center=True).mean())
        y = y.groupby(df["track"]).transform(lambda s: s.rolling(smooth, 1, center=True).mean())

    # Heading from displacement over +/-3 frames; held while (nearly) stationary.
    xg, yg = x.groupby(df["track"]), y.groupby(df["track"])
    dx = xg.shift(-3).fillna(x) - xg.shift(3).fillna(x)
    dy = yg.shift(-3).fillna(y) - yg.shift(3).fillna(y)
    d = np.hypot(dx, dy)
    moving = d > 0.3
    hx = (dx / d).where(moving)
    hy = (dy / d).where(moving)
    hx = hx.groupby(df["track"]).ffill()
    hy = hy.groupby(df["track"]).ffill()
    hx = hx.groupby(df["track"]).bfill().fillna(0.0)
    hy = hy.groupby(df["track"]).bfill().fillna(1.0)

    length = df["v_length"] * FT
    out = pd.DataFrame(
        {
            "track": df["track"],
            "vehicle_id": df["vehicle_id"],
            "t": df["t"],
            # NGSIM Local_X/Y is the front-centre of the vehicle.
            "x": x - hx * length / 2,
            "y": y - hy * length / 2,
            "hx": hx,
            "hy": hy,
            "speed": df["v_vel"] * FT,
            "length": length,
            "width": df["v_width"] * FT,
            "lane": df["lane_id"] if "lane_id" in df.columns else -1,
            "direction": df["direction"] if "direction" in df.columns else -1,
            "movement": df["movement"] if "movement" in df.columns else -1,
        }
    )
    out.attrs["n_tracks"] = int(g.ngroups)
    return out


def load_conflicts(path) -> pd.DataFrame:
    """Read pre-computed conflict records (e.g. an SSAM or video-analytics export).

    Required: ttc (s), pet (s), x, y (metres, intersection-centred).
    Optional: conflict_type, angle (deg), max_speed (m/s), delta_v (m/s).
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ["ttc", "pet", "x", "y"] if c not in df.columns]
    if missing:
        raise ValueError(f"missing conflict columns: {missing}")
    if "conflict_type" not in df.columns:
        if "angle" not in df.columns:
            raise ValueError("need either conflict_type or angle")
        from .classify import classify_by_angle

        df["conflict_type"] = df["angle"].map(classify_by_angle)
    return df
