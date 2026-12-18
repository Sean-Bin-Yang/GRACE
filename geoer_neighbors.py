"""Builds the neighborhood JSON Geo-ER's own attention mechanism needs
(name1/name2/neigh1/neigh2/dist1/dist2 per candidate pair), adapted from the
official Geo-ER repo's search_neighbors.py (github.com/PasqualeTurin/Geo-ER)
to GRACE's data format instead of Geo-ER's raw OSM+Yelp CSVs.


Usage: python geoer_neighbors.py --city sin
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
from difflib import SequenceMatcher
from math import radians, sin as msin, cos, sqrt, atan2

import numpy as np
import pandas as pd

NEIGHBORHOOD_RADIUS = 1000  # meters, matches the official Geo-ER default


def similar(a, b):
    return SequenceMatcher(None, a, b).ratio()


def jaccard(a, b):
    a, b = set(a), set(b)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def haversine_m_vec(lat1, lon1, lat2_arr, lon2_arr):
    """Vectorized haversine distance from one point to an array of points."""
    R = 6373000.0
    lat1r, lon1r = np.radians(lat1), np.radians(lon1)
    lat2r, lon2r = np.radians(lat2_arr), np.radians(lon2_arr)
    dlat, dlon = lat2r - lat1r, lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def build_pool(base):
    """Union of every unique entity (by id) across all 3 splits of this city."""
    pool = {}
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(f"{base}/{split}.csv", index_col=0)
        for _, row in df.iterrows():
            for prefix in ["h", "t"]:
                eid = row[f"{prefix}_id"]
                if eid not in pool:
                    pool[eid] = {
                        "name": str(row[f"{prefix}_name"]).lower(),
                        "lat": float(row[f"{prefix}_latitude"]),
                        "lon": float(row[f"{prefix}_longitude"]),
                    }
    return pool


def neighbors_of(eid, ent, pool_ids, pool_lats, pool_lons, pool_names, exclude_id):
    name, lat, lon = ent["name"], ent["lat"], ent["lon"]
    d_all = haversine_m_vec(lat, lon, pool_lats, pool_lons)
    within = np.where(d_all < NEIGHBORHOOD_RADIUS)[0]
    neigh, dist = [], []
    name_tokens = set(name.split())
    for idx in within:
        oid = pool_ids[idx]
        if oid == eid or oid == exclude_id:
            continue
        oname = pool_names[idx]
        otoks = set(oname.split())
        j = len(name_tokens & otoks) / len(name_tokens | otoks) if (name_tokens and otoks) else 0.0
        if j > 0.4 or similar(name, oname) > 0.75:
            neigh.append(oname)
            dist.append(round(float(d_all[idx])))
    return neigh, dist


def build_split(df, pool):
    pool_ids = np.array(list(pool.keys()), dtype=object)
    pool_lats = np.array([pool[k]["lat"] for k in pool_ids])
    pool_lons = np.array([pool[k]["lon"] for k in pool_ids])
    pool_names = np.array([pool[k]["name"] for k in pool_ids], dtype=object)

    entries = []
    for i, (_, row) in enumerate(df.iterrows()):
        h_id, t_id = row["h_id"], row["t_id"]
        h = pool[h_id]
        t = pool[t_id]
        neigh1, dist1 = neighbors_of(h_id, h, pool_ids, pool_lats, pool_lons, pool_names, t_id)
        neigh2, dist2 = neighbors_of(t_id, t, pool_ids, pool_lats, pool_lons, pool_names, h_id)
        entries.append({
            "name1": h["name"], "name2": t["name"],
            "neigh1": neigh1, "neigh2": neigh2,
            "dist1": dist1, "dist2": dist2,
        })
        if (i + 1) % 2000 == 0:
            print(f"    ...{i+1}/{len(df)}", flush=True)
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, required=True)
    hp = parser.parse_args()

    base = f"data/KGC/{hp.city}"
    print(f"Building entity pool for {hp.city} ...")
    pool = build_pool(base)
    print(f"  pool size: {len(pool)} unique entities")

    out_dir = f"geoer_neighbors_{hp.city}"
    os.makedirs(out_dir, exist_ok=True)
    for split in ["train", "valid", "test"]:
        df = pd.read_csv(f"{base}/{split}.csv", index_col=0)
        print(f"  {split}: {len(df)} pairs ...")
        entries = build_split(df, pool)
        n_with_neigh = sum(1 for e in entries if e["neigh1"] or e["neigh2"])
        with open(f"{out_dir}/{split}.json", "w") as f:
            json.dump(entries, f)
        print(f"    wrote {out_dir}/{split}.json ({n_with_neigh}/{len(entries)} pairs have >=1 neighbor)")
