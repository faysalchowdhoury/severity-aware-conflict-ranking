"""Severity-aware conflict ranking on NGSIM arterial trajectories: python run.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from figures_severity import fig_diagram, fig_ranks
from severity import add_delta_v, attach_motion, rank_zones
from ssam.figures import fig_countermeasures, fig_ttc_pet
from ssam.hotspots import prioritise, severity_weight, zone_of
from ssam.io import FT, prepare
from ssam.surrogate import detect_conflicts

SITES = {"lankershim": "Lankershim", "peachtree": "Peachtree"}
SCENARIOS = {"TTC only": (0, 0), "k=1, no braking": (1, 0), "k=2, no braking": (2, 0),
             "k=4, no braking": (4, 0), "k=2, 4 m/s2": (2, 4), "k=2, 8 m/s2": (2, 8)}
SMOOTH = [5, 0, 11]  # frames; the first is the main analysis
MAX_ANGLE = 150  # degrees; near-head-on pairs are treated as tracking or heading errors
RADIUS = 250 * FT  # conflicts farther than this from every intersection are excluded
DATA = ROOT / "data" / "ngsim"
URL = "https://data.transportation.gov/resource/8ect-6jqj.csv"
COLS = ("location,vehicle_id,frame_id,global_time,local_x,local_y,v_length,v_width,v_vel,"
        "lane_id,int_id,direction,movement")


def download(site):
    path = DATA / f"{site}.csv"
    if not path.exists():
        from urllib.parse import urlencode
        from urllib.request import urlretrieve
        path.parent.mkdir(parents=True, exist_ok=True)
        q = {"$select": COLS, "$where": f"location='{site}'", "$limit": 3000000}
        urlretrieve(f"{URL}?{urlencode(q)}", path)
    return path


def centres(path):
    """Intersection centres (m): midpoint of the positions NGSIM tags with each int_id."""
    d = pd.read_csv(path, usecols=["local_x", "local_y", "int_id"], thousands=",")
    g = d[d["int_id"] > 0].groupby("int_id")
    return ((g[["local_x", "local_y"]].quantile(0.01) + g[["local_x", "local_y"]].quantile(0.99)) / 2) * FT


def periods(path):
    """Split a site file into recording periods (constant global_time - 100 x frame_id).

    Vehicle IDs restart in each period, and the two Peachtree periods carry
    overlapping timestamps, so analysing them together puts vehicles from
    different times of day on the road at once.
    """
    d = pd.read_csv(path, thousands=",")
    for _, p in d.groupby(d["global_time"] - 100 * d["frame_id"]):
        yield p


def analyse(site, smooth):
    path = download(site)
    mid = centres(path)
    parts, kept, positions = [], [], []
    stats = dict(site=SITES[site], smooth=smooth, periods=0, rows=0, vehicles=0, encounters=0,
                 conflicts=0, conflicts_beyond_radius=0, overlap_encounters_excluded=0)
    for n, raw in enumerate(periods(path), 1):
        traj = prepare(raw, smooth=smooth)
        events = detect_conflicts(traj)
        d = np.hypot(events["x"].to_numpy()[:, None] - mid["local_x"].to_numpy(),
                     events["y"].to_numpy()[:, None] - mid["local_y"].to_numpy())
        near = d.argmin(axis=1)
        events = events.assign(site=SITES[site], period=n, intersection=mid.index.to_numpy()[near].astype(int),
                               rx=events["x"] - mid["local_x"].to_numpy()[near],
                               ry=events["y"] - mid["local_y"].to_numpy()[near])
        keep = d.min(axis=1) <= RADIUS
        conf = events[events["is_conflict"] & keep].reset_index(drop=True)
        parts.append(attach_motion(conf, traj))
        kept.append(events[keep])
        positions.append(traj[["x", "y"]].to_numpy()[::20])
        for key, value in dict(periods=1, rows=len(traj), vehicles=int(traj["track"].nunique()),
                               encounters=int(keep.sum()), conflicts=len(conf),
                               conflicts_beyond_radius=int((events["is_conflict"] & ~keep).sum()),
                               overlap_encounters_excluded=events.attrs["n_overlap_excluded"]).items():
            stats[key] += value
    conf = pd.concat(parts, ignore_index=True)
    conf["zone"] = [f"{SITES[site]} I{i}: {zone_of(x, y)}"
                    for i, x, y in zip(conf["intersection"], conf["rx"], conf["ry"])]
    stats["head_on_removed"] = int((conf["angle"] > MAX_ANGLE).sum())
    background = (np.concatenate(positions), mid[["local_x", "local_y"]])
    return pd.concat(kept, ignore_index=True), conf, stats, background


def bootstrap_top(c, k, decel, n=4000, seed=0):
    """Share of resamples (conflicts drawn with replacement) in which each zone ranks first."""
    codes, zones = pd.factorize(c["zone"])
    score = (severity_weight(c["ttc"]) * add_delta_v(c, decel) ** k).to_numpy()
    rng = np.random.default_rng(seed)
    wins = np.zeros(len(zones))
    for _ in range(n):
        i = rng.integers(0, len(c), len(c))
        wins[np.bincount(codes[i], weights=score[i], minlength=len(zones)).argmax()] += 1
    return pd.Series(wins / n, index=zones)


def compare(base, other):
    j = base[["rank"]].join(other["rank"], rsuffix="_s")
    return dict(top_zone=other.index[0], top_changed=other.index[0] != base.index[0],
                top5_shared=len(set(base.index[:5]) & set(other.index[:5])),
                rank_correlation=round(float(j["rank"].rank().corr(j["rank_s"].rank())), 2))


def with_head_on_check(c_all, out):
    """Repeat the comparison with the removed near-head-on conflicts put back."""
    base = rank_zones(c_all, 0, 0)
    rows = []
    for n, p in SCENARIOS.items():
        r = rank_zones(c_all, *p)
        top = bootstrap_top(c_all, *p)
        rows.append(dict(scenario=n, conflicts=len(c_all), **compare(base, r),
                         bootstrap_top_share=round(float(top[r.index[0]]), 2)))
    table = pd.DataFrame(rows)
    table.to_csv(out / "sensitivity_with_head_on.csv", index=False)
    print(table.to_string(index=False), flush=True)


def main():
    out, assets = ROOT / "outputs", ROOT / "assets"
    out.mkdir(exist_ok=True)
    assets.mkdir(exist_ok=True)
    stats, rows = [], []
    for smooth in SMOOTH:
        parts = [analyse(s, smooth) for s in SITES]
        events = pd.concat([p[0] for p in parts], ignore_index=True)
        c_all = pd.concat([p[1] for p in parts], ignore_index=True)
        c = c_all[c_all["angle"] <= MAX_ANGLE].reset_index(drop=True)
        events = events[events["angle"] <= MAX_ANGLE].reset_index(drop=True)
        stats += [p[2] for p in parts]
        ranks = {n: rank_zones(c, *p) for n, p in SCENARIOS.items()}
        for n, r in ranks.items():
            top = bootstrap_top(c, *SCENARIOS[n])
            rows.append(dict(smooth=smooth, scenario=n, **compare(ranks["TTC only"], r),
                             bootstrap_top_share=round(float(top[r.index[0]]), 2)))
        if smooth != SMOOTH[0]:
            continue
        label = "NGSIM Lankershim Blvd and Peachtree St trajectories (US DOT, CC BY-SA 3.0), smoothing 5 frames"
        for d in (0, 4, 8):
            c[f"delta_v_{d}"] = add_delta_v(c, d)
        c.drop(columns=["a", "b"]).round(3).to_csv(out / "conflicts.csv", index=False)
        pd.concat(ranks, names=["scenario"]).to_csv(out / "zone_rankings.csv")
        types = c.groupby("conflict_type")[["delta_v_0", "delta_v_4", "delta_v_8"]].median().round(2)
        types["n"] = c["conflict_type"].value_counts()
        types.to_csv(out / "delta_v_by_type.csv")
        ranking = []
        for (site, i), g in c.groupby(["site", "intersection"]):
            r = prioritise(g.assign(x=g["rx"], y=g["ry"]))
            r["zone"] = f"{site} I{i}: " + r["zone"]
            ranking.append(r)
        ranking = pd.concat(ranking).sort_values(["score", "conflicts"], ascending=False)
        ranking.to_csv(out / "countermeasure_ranking.csv", index=False)
        fig_diagram(c, {p[2]["site"]: p[3] for p in parts}, assets / "fig1_conflict_diagram.png", label)
        fig_ttc_pet(events, assets / "fig2_ttc_pet_distribution.png", label)
        fig_countermeasures(ranking, assets / "fig3_countermeasure_impact.png", label)
        fig_ranks(ranks, assets / "fig4_severity_rank_change.png", label)
        with_head_on_check(c_all, out)
        print(types.to_string(), flush=True)
        for n, r in ranks.items():
            print(n, "|", "; ".join(f"{z} ({s:.0%})" for z, s in zip(r.index[:3], r["share"][:3])), flush=True)
    pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
    (out / "summary.json").write_text(json.dumps(stats, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
