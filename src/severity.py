"""Potential collision severity for traffic conflicts, and severity-aware zone ranking.

Delta-V is for equal masses in a perfectly plastic impact: half the relative
speed vector, so it reflects both speeds and collision angle. Braking is a
simplification: both vehicles brake at `decel` for the whole TTC, on unchanged
headings. It is NOT the Extended Delta-V of Laureshyn et al. (2017).
"""
import numpy as np
import pandas as pd

from ssam.hotspots import severity_weight, zone_of


def delta_v(va, ha, vb, hb, ttc=0.0, decel=0.0):
    """Delta-V (m/s). va, vb: speeds (n,); ha, hb: unit headings (n, 2)."""
    va = np.maximum(np.asarray(va, float) - decel * np.asarray(ttc, float), 0.0)
    vb = np.maximum(np.asarray(vb, float) - decel * np.asarray(ttc, float), 0.0)
    return np.linalg.norm(va[:, None] * ha - vb[:, None] * hb, axis=1) / 2


def attach_motion(conflicts: pd.DataFrame, traj: pd.DataFrame) -> pd.DataFrame:
    """Add each vehicle's speed and heading at the conflict instant."""
    cols = traj[["track", "t", "speed", "hx", "hy"]]
    out = conflicts
    for side in ("a", "b"):
        r = cols.rename(columns={"track": side, "speed": f"v_{side}", "hx": f"hx_{side}", "hy": f"hy_{side}"})
        out = out.merge(r, on=[side, "t"], how="left", validate="many_to_one")
    if out[["v_a", "v_b"]].isna().any().any():
        raise ValueError("conflict instant not found in trajectories")
    return out


def add_delta_v(c: pd.DataFrame, decel: float) -> np.ndarray:
    return delta_v(c["v_a"], c[["hx_a", "hy_a"]].to_numpy(), c["v_b"], c[["hx_b", "hy_b"]].to_numpy(),
                   c["ttc"], decel)


def rank_zones(c: pd.DataFrame, k: float = 0.0, decel: float = 0.0) -> pd.DataFrame:
    """score = sum of TTC weight x (Delta-V)^k. k = 0 reproduces the TTC-only score."""
    zone = c["zone"] if "zone" in c else [zone_of(x, y) for x, y in zip(c["x"], c["y"])]
    z = c.assign(zone=zone,
                 score=severity_weight(c["ttc"]) * add_delta_v(c, decel) ** k)
    out = z.groupby("zone").agg(conflicts=("ttc", "size"), score=("score", "sum"))
    out["share"] = out["score"] / out["score"].sum()
    out["rank"] = out["score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["rank", "conflicts"], ascending=[True, False])
