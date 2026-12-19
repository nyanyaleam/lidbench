# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Allocation priority index.

Before optimising *how much* to build, the benchmark establishes *where* a
programme would start. Each zone is scored on five criteria, min-max normalised
within the network and combined by entropy weighting tempered by an analytic
hierarchy process (AHP) prior.

The index has one role in the optimisation experiments: it biases the shared
initial design of experiments, so that no algorithm is advantaged by a better
starting point. It is an experimental control, not a contribution.

**It is degenerate where the zone count is small.** With two zones, min-max
normalisation returns a criterion matrix of ones and zeros and the resulting
separation is an artefact of the normalisation rather than a statement about
the catchment. Read the index as informative from roughly eight zones upward;
:func:`priority_index` warns below five.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Dict

import numpy as np
import pandas as pd

#: Criterion order used throughout.
CRITERIA = ("flood_risk", "imperviousness", "lid_capacity",
            "runoff_density", "compactness")

#: AHP prior over the criteria, reflecting engineering judgement.
AHP_PRIOR: Dict[str, float] = {
    "flood_risk": 0.30, "imperviousness": 0.22, "lid_capacity": 0.20,
    "runoff_density": 0.15, "compactness": 0.13,
}


def minmax(v: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]; a constant vector maps to all zeros."""
    v = np.asarray(v, dtype=float)
    lo, hi = np.nanmin(v), np.nanmax(v)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def entropy_weights(matrix: np.ndarray) -> np.ndarray:
    """Entropy weights for a (n_zones, n_criteria) normalised matrix.

    A criterion that varies little across the zones of a network carries little
    information and receives little weight. This is the intended behaviour: a
    criterion that is nearly constant should not drive the ranking.
    """
    m = np.asarray(matrix, dtype=float)
    n, k = m.shape
    if n < 2:
        return np.full(k, 1.0 / k)
    p = m + 1e-12
    p = p / p.sum(axis=0, keepdims=True)
    e = -(p * np.log(p)).sum(axis=0) / np.log(n)
    d = 1.0 - e
    if d.sum() <= 1e-12:
        return np.full(k, 1.0 / k)
    return d / d.sum()


def priority_index(criteria: pd.DataFrame, *, prior: Dict[str, float] | None = None,
                   temper: float = 0.5) -> pd.DataFrame:
    """Combine per-zone criterion scores into a priority index.

    Parameters
    ----------
    criteria
        One row per zone, columns a subset of :data:`CRITERIA`, in raw units.
    prior
        AHP prior over criteria. Defaults to :data:`AHP_PRIOR`.
    temper
        Mixing weight between the entropy weights and the prior. ``0`` uses the
        prior alone, ``1`` the entropy weights alone, ``0.5`` the paper's
        tempering.

    Returns
    -------
    DataFrame
        The normalised criterion matrix with a ``priority`` column appended,
        and the combined weights available as ``df.attrs['weights']``.
    """
    prior = dict(AHP_PRIOR if prior is None else prior)
    cols = [c for c in CRITERIA if c in criteria.columns]
    if not cols:
        raise ValueError(
            f"criteria must contain at least one of {CRITERIA}; got {list(criteria.columns)}"
        )
    if len(criteria) < 5:
        warnings.warn(
            f"priority index computed over {len(criteria)} zones; min-max "
            "normalisation is degenerate below about five zones and the index "
            "should not be read as a statement about the catchment",
            stacklevel=2,
        )
    norm = pd.DataFrame({c: minmax(criteria[c].to_numpy()) for c in cols},
                        index=criteria.index)
    w_ent = entropy_weights(norm.to_numpy())
    w_pri = np.array([prior.get(c, 0.0) for c in cols], dtype=float)
    w_pri = w_pri / w_pri.sum() if w_pri.sum() > 0 else np.full(len(cols), 1 / len(cols))
    w = temper * w_ent + (1 - temper) * w_pri
    w = w / w.sum()
    out = norm.copy()
    out["priority"] = norm.to_numpy() @ w
    out.attrs["weights"] = dict(zip(cols, w))
    out.attrs["entropy_weights"] = dict(zip(cols, w_ent))
    out.attrs["prior_weights"] = dict(zip(cols, w_pri))
    return out


def priority_from_design(design: pd.DataFrame, zones: Sequence[int],
                         **kwargs) -> pd.DataFrame:
    """Build the criterion matrix from a network's decision-space table.

    ``flood_risk`` uses baseline node flood volume draining each zone where the
    table carries it, and falls back to impervious area otherwise; the fallback
    is reported in ``df.attrs['flood_risk_source']``.
    """
    df = design.copy()
    df["zone"] = list(map(int, zones))
    g = df.groupby("zone")
    source = "node_flood_m3" if "node_flood_m3" in df.columns else "imp_a (fallback)"
    flood = (g["node_flood_m3"].sum() if "node_flood_m3" in df.columns
             else g["imp_a"].sum())
    crit = pd.DataFrame({
        "flood_risk": flood,
        "imperviousness": g["imp_a"].sum() / g["area"].sum(),
        "lid_capacity": g[["GR", "PP", "BC"]].sum().sum(axis=1) / g["area"].sum(),
        "runoff_density": g["imp_a"].sum() / g["area"].sum(),
        "compactness": 1.0 / g.size(),
    })
    out = priority_index(crit, **kwargs)
    out.attrs["flood_risk_source"] = source
    return out
