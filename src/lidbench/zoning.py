# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Allocation zones.

Optimising a coverage fraction for every subcatchment separately would make
dimensionality a property of model discretisation rather than of the decision,
and would produce designs no utility could stage. Each network is therefore
partitioned into spatially contiguous zones by k-means on subcatchment
centroids. A zone is the unit at which a programme would be tendered and built.

The default zone counts reproduce the paper: eight zones for networks of 19
subcatchments or more, five for Astlingen and two for Theta, which has only two
subcatchments.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Dict

import numpy as np
import pandas as pd

#: Zone counts used in the paper, by network.
DEFAULT_N_ZONES: Dict[str, int] = {
    "theta": 2, "zeta": 5, "gamma": 8, "epsilon": 8, "lancaster": 8, "beta": 8,
}


def default_n_zones(name: str, n_sub: int) -> int:
    """Zone count for a network: the paper's value, else the general rule."""
    if name in DEFAULT_N_ZONES:
        return DEFAULT_N_ZONES[name]
    if n_sub >= 19:
        return 8
    return max(2, min(5, n_sub))


def kmeans_zones(xy: np.ndarray, n_zones: int, *, seed: int = 0,
                 n_init: int = 25) -> np.ndarray:
    """Assign each row of ``xy`` to one of ``n_zones`` clusters.

    Uses k-means on centroid coordinates with a fixed seed, so the partition is
    reproducible. Coordinates are standardised first, which keeps the result
    independent of the model's coordinate units.

    Returns
    -------
    ndarray of int
        Zone index per row, relabelled so that zone 0 is the one whose centroid
        is closest to the origin of the standardised coordinates. The
        relabelling makes zone indices stable across runs and platforms, which
        matters because zone indices appear in published figures.
    """
    from sklearn.cluster import KMeans

    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy must be (n, 2), got {xy.shape}")
    n_zones = int(min(n_zones, len(xy)))
    mu, sd = xy.mean(0), xy.std(0)
    sd[sd == 0] = 1.0
    z = (xy - mu) / sd
    km = KMeans(n_clusters=n_zones, n_init=n_init, random_state=seed).fit(z)
    centres = km.cluster_centers_
    order = np.argsort(np.linalg.norm(centres, axis=1))
    remap = np.empty(n_zones, dtype=int)
    remap[order] = np.arange(n_zones)
    return remap[km.labels_]


def zone_table(subs: Sequence[str], zones: Sequence[int]) -> pd.DataFrame:
    """Tidy ``subcatchment -> zone`` mapping."""
    return pd.DataFrame({"subcatchment": list(subs), "zone": list(map(int, zones))})
