#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Assemble src/lidbench/data/ from the prepared benchmark dataset.

This script is kept in the repository so that every file under ``data/`` can be
traced to the dataset it came from. It does not run SWMM and it does not alter
any hydraulics: it copies the prepared models, derives the fixed zone
assignment by k-means on subcatchment centroids, and writes one spec per
network.

Usage::

    python scripts/build_benchmark_data.py --source /path/to/dataset
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "src" / "lidbench" / "data"

# name -> (label, us_units, n_zones)
NETWORKS = {
    "theta":     ("Theta",     False, 2),
    "zeta":      ("Astlingen", False, 5),
    "gamma":     ("Gamma",     True,  8),
    "epsilon":   ("Epsilon",   True,  8),
    "lancaster": ("Lancaster", True,  8),
    "beta":      ("Beta",      True,  8),
}

_SECTION = re.compile(r"^\[([A-Za-z_0-9]+)\]")


def read_sections(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = None
    for line in path.read_text(errors="replace").splitlines():
        s = line.strip()
        m = _SECTION.match(s)
        if m:
            cur = m.group(1).upper()
            out.setdefault(cur, [])
            continue
        if cur is None or not s or s.startswith(";"):
            continue
        out[cur].append(s)
    return out


def centroids(sections: dict[str, list[str]], subs: list[str]) -> np.ndarray:
    """Subcatchment centroids from [Polygons], falling back to the outlet node."""
    poly: dict[str, list[tuple[float, float]]] = {}
    for line in sections.get("POLYGONS", []):
        p = line.split()
        if len(p) >= 3:
            try:
                poly.setdefault(p[0], []).append((float(p[1]), float(p[2])))
            except ValueError:
                continue
    coords: dict[str, tuple[float, float]] = {}
    for line in sections.get("COORDINATES", []):
        p = line.split()
        if len(p) >= 3:
            try:
                coords[p[0]] = (float(p[1]), float(p[2]))
            except ValueError:
                continue
    outlet = {}
    for line in sections.get("SUBCATCHMENTS", []):
        p = line.split()
        if len(p) >= 3:
            outlet[p[0]] = p[2]

    xy, missing = [], 0
    for s in subs:
        if s in poly and poly[s]:
            a = np.array(poly[s], dtype=float)
            xy.append(a.mean(axis=0))
        elif s in outlet and outlet[s] in coords:
            xy.append(np.array(coords[outlet[s]], dtype=float))
        else:
            missing += 1
            xy.append(np.array([np.nan, np.nan]))
    arr = np.array(xy, dtype=float)
    if missing:
        # place unknown subcatchments at the mean, so k-means still runs
        mean = np.nanmean(arr, axis=0)
        if not np.all(np.isfinite(mean)):
            mean = np.zeros(2)
        arr[~np.isfinite(arr).all(axis=1)] = mean
        print(f"    warning: {missing} subcatchments had no coordinates")
    return arr


def kmeans_zones(xy: np.ndarray, n_zones: int, seed: int = 0) -> np.ndarray:
    from sklearn.cluster import KMeans
    n_zones = int(min(n_zones, len(xy)))
    mu, sd = xy.mean(0), xy.std(0)
    sd[sd == 0] = 1.0
    z = (xy - mu) / sd
    km = KMeans(n_clusters=n_zones, n_init=25, random_state=seed).fit(z)
    order = np.argsort(np.linalg.norm(km.cluster_centers_, axis=1))
    remap = np.empty(n_zones, dtype=int)
    remap[order] = np.arange(n_zones)
    return remap[km.labels_]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path,
                    help="the prepared benchmark dataset directory")
    ap.add_argument("--summary", type=Path, default=None,
                    help="optimiser_summary.csv with the published baselines")
    args = ap.parse_args()
    src = args.source

    net_summary = pd.read_csv(src / "network_summary.csv")
    noise = pd.read_csv(src / "numerical_noise_floor.csv").set_index("network")
    def summary_row(name: str, label: str) -> pd.Series:
        """The dataset's summary table keys some networks by label, some by name."""
        keys = net_summary["network"].astype(str)
        for want in (label, name):
            hit = net_summary[keys.str.lower() == want.lower()]
            if len(hit):
                return hit.iloc[0]
        raise KeyError(
            f"neither {label!r} nor {name!r} is in network_summary.csv "
            f"({sorted(keys)})"
        )

    for name, (label, us, n_zones) in NETWORKS.items():
        print(f"{name}:")
        out = DATA / "networks" / name
        out.mkdir(parents=True, exist_ok=True)

        inp = src / "inp" / f"{name}_lid.inp"
        shutil.copy(inp, out / "model.inp")
        design = pd.read_csv(src / "inp" / f"{name}_decision_space.csv")
        design.to_csv(out / "decision_space.csv", index=False)

        subs = design["sub"].astype(str).tolist()
        sections = read_sections(inp)
        xy = centroids(sections, subs)
        zones = kmeans_zones(xy, n_zones)
        pd.DataFrame({"subcatchment": subs, "zone": zones,
                      "x": xy[:, 0], "y": xy[:, 1]}).to_csv(out / "zones.csv", index=False)

        row = summary_row(name, label)
        spec = dict(
            name=name, label=label, us_units=bool(us),
            n_sub=int(row["subcatchments"]), n_zones=int(n_zones),
            area_ha=float(row["area_ha"]), imperv_pct=float(row["imperv_pct"]),
            max_lid_pct=float(row["max_lid_pct"]), window_h=int(row["window_h"]),
            s_per_eval=float(row["s_per_eval"]),
            noise_pct=float(noise.loc[name, "spread_pct"]),
            base_flood_m3=float(row["base_flood_m3"]),
            max_reduction_pct=float(row["red_pct"]),
        )
        (out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        print(f"    D={3 * n_zones}, zones={sorted(set(zones.tolist()))}, "
              f"noise={spec['noise_pct']:.2f}%")

    # storms
    sdir = DATA / "storms"
    sdir.mkdir(parents=True, exist_ok=True)
    ens = src / "storm_ensemble"
    if ens.is_dir():
        for f in sorted(ens.glob("storm_*.npy")):
            shutil.copy(f, sdir / f.name)
        shutil.copy(ens / "ensemble_index.csv", sdir / "ensemble_index.csv")
        print(f"storms: {len(list(sdir.glob('storm_*.npy')))} ensemble members")

    # reference baselines
    rdir = DATA / "reference"
    rdir.mkdir(parents=True, exist_ok=True)
    if args.summary and args.summary.exists():
        s = pd.read_csv(args.summary)
        s.to_csv(rdir / "optimiser_summary.csv", index=False)
        s["implied"] = s["median_J"] / (1 + s["median_gap_pct"] / 100.0)
        best = (s.groupby("network")["implied"].median()
                 .rename("best_f").reset_index())
        best.to_csv(rdir / "best_known.csv", index=False)
        print("reference: best known objective per network")
        print(best.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
