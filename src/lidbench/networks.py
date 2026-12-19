# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The six benchmark networks.

Each network ships with its SWMM model, a decision-space table giving the
buildable area of each LID type per subcatchment, a fixed zone assignment, and
the measured quantities that define the scoring instrument: the simulation
window, the no-LID baseline flood volume, the per-evaluation wall-clock cost
and the numerical noise floor.

The six span four properties an allocation experiment is sensitive to: network
size, decision dimension, evaluation cost (a factor of more than 250 from end
to end) and numerical conditioning. They do not span geography or climate, and
no result here supports a claim about a real catchment.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ._paths import data_dir, network_dir

#: Fraction of a subcatchment's impervious area that each LID type can occupy.
#: A modelling assumption inherited with the source models, not a survey, so
#: buildable area is a fixed rescaling of imperviousness.
BUILDABLE_SHARE: Dict[str, float] = {"GR": 0.450, "PP": 0.165, "BC": 0.0128}

#: Unit construction cost per m2, after Feng et al. (2025). Only relative costs
#: affect the optimisation, since cost enters the objective normalised by the
#: cost of full conversion.
UNIT_COST: Dict[str, float] = {"GR": 515.0, "PP": 420.0, "BC": 580.0}

LID_TYPES = ("GR", "PP", "BC")


@dataclass(frozen=True)
class Network:
    """One benchmark network.

    Attributes
    ----------
    name
        Short identifier, e.g. ``"gamma"``.
    label
        Display name used in figures, e.g. ``"Gamma"``.
    n_zones
        Number of allocation zones, which fixes ``D = 3 * n_zones``.
    window_h
        Simulation window in hours, chosen per network by extending until total
        flood volume changed by less than 1%.
    noise_pct
        Numerical noise floor: the spread in the objective produced by the
        routing time step alone, with the design held fixed. Differences
        smaller than this cannot be attributed to the search.
    base_flood_m3
        No-LID baseline flood volume under the design storm. The denominator of
        the flood term of the objective.
    s_per_eval
        Wall-clock seconds for one SWMM evaluation, measured on the reference
        machine. Fixes what any evaluation budget costs.
    design
        Decision-space table, one row per subcatchment.
    """

    name: str
    label: str
    n_zones: int
    window_h: int
    noise_pct: float
    base_flood_m3: float
    s_per_eval: float
    us_units: bool
    n_sub: int
    area_ha: float
    imperv_pct: float
    max_lid_pct: float
    design: pd.DataFrame = field(repr=False)
    zones: np.ndarray = field(repr=False)
    inp_path: Path = field(repr=False)

    # -- derived -------------------------------------------------------------

    @property
    def D(self) -> int:
        """Number of decision variables, ``3 * n_zones``."""
        return 3 * self.n_zones

    @property
    def buildable_m2(self) -> Dict[str, float]:
        """Total buildable area per LID type, in m2."""
        from .swmmio import M2_PER_FT2
        k = M2_PER_FT2 if self.us_units else 1.0
        return {t: float(self.design[t].sum()) * k for t in LID_TYPES}

    @property
    def cost_max(self) -> float:
        """Cost of converting every buildable square metre."""
        b = self.buildable_m2
        return float(sum(b[t] * UNIT_COST[t] for t in LID_TYPES))

    def zone_of(self, subcatchment: str) -> int:
        idx = self.design.index[self.design["sub"].astype(str) == str(subcatchment)]
        if len(idx) == 0:
            raise KeyError(f"{subcatchment!r} is not a subcatchment of {self.name}")
        return int(self.zones[idx[0]])

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (f"{self.label}: {self.n_sub} subcatchments, {self.n_zones} zones, "
                f"D={self.D}, noise floor {self.noise_pct:.2f}%, "
                f"{self.s_per_eval:.3f} s/eval")


def list_networks() -> List[str]:
    """Names of the benchmark networks, in order of evaluation cost."""
    root = data_dir() / "networks"
    if not root.is_dir():
        return []
    names = [p.name for p in sorted(root.iterdir()) if (p / "spec.json").exists()]
    def key(n: str) -> float:
        try:
            return float(json.loads((root / n / "spec.json").read_text())["s_per_eval"])
        except Exception:  # pragma: no cover - defensive
            return float("inf")
    return sorted(names, key=key)


@cache
def load_network(name: str) -> Network:
    """Load a benchmark network by name. Cached; the result is immutable."""
    name = str(name).lower()
    d = network_dir(name)
    spec = json.loads((d / "spec.json").read_text())
    design = pd.read_csv(d / "decision_space.csv")
    from .swmmio import subcatchment_id
    design["sub"] = [subcatchment_id(v) for v in design["sub"].to_numpy()]
    zones = pd.read_csv(d / "zones.csv")["zone"].to_numpy(dtype=int)
    if len(zones) != len(design):
        raise ValueError(
            f"{name}: {len(zones)} zone labels for {len(design)} subcatchments"
        )
    return Network(
        name=name,
        label=spec["label"],
        n_zones=int(spec["n_zones"]),
        window_h=int(spec["window_h"]),
        noise_pct=float(spec["noise_pct"]),
        base_flood_m3=float(spec["base_flood_m3"]),
        s_per_eval=float(spec["s_per_eval"]),
        us_units=bool(spec["us_units"]),
        n_sub=int(spec["n_sub"]),
        area_ha=float(spec["area_ha"]),
        imperv_pct=float(spec["imperv_pct"]),
        max_lid_pct=float(spec["max_lid_pct"]),
        design=design,
        zones=zones,
        inp_path=d / "model.inp",
    )


def network_summary() -> pd.DataFrame:
    """Table 1 of the paper: one row per network."""
    rows = []
    for n in list_networks():
        net = load_network(n)
        rows.append(dict(
            network=net.label, subcatchments=net.n_sub, area_ha=net.area_ha,
            imperv_pct=net.imperv_pct, zones=net.n_zones, D=net.D,
            max_lid_pct=net.max_lid_pct, window_h=net.window_h,
            s_per_eval=net.s_per_eval, noise_pct=net.noise_pct,
            base_flood_m3=net.base_flood_m3,
        ))
    return pd.DataFrame(rows)


def areas_from_x(net: Network, x: Sequence[float]) -> pd.DataFrame:
    """Map a decision vector to per-subcatchment LID areas.

    ``x`` holds one coverage fraction per (zone, LID type) pair, ordered
    zone-major: ``[z0_GR, z0_PP, z0_BC, z1_GR, ...]``. A coverage of 1.0 means
    every buildable square metre of that type in that zone is converted, so the
    formulation cannot exceed physical availability and needs no penalty term
    or repair operator.

    Returns
    -------
    DataFrame
        A copy of the decision-space table with ``GR``, ``PP`` and ``BC``
        scaled to the requested coverage, in the model's own area units.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size != net.D:
        raise ValueError(f"{net.name} expects D={net.D} decision variables, got {x.size}")
    if np.any(x < -1e-9) or np.any(x > 1 + 1e-9):
        raise ValueError("decision variables must lie in [0, 1]")
    x = np.clip(x, 0.0, 1.0)
    cov = x.reshape(net.n_zones, 3)          # rows: zones, cols: GR, PP, BC
    out = net.design.copy()
    for j, t in enumerate(LID_TYPES):
        out[t] = net.design[t].to_numpy() * cov[net.zones, j]
    return out


def cost_of(net: Network, areas: pd.DataFrame) -> float:
    """Construction cost of an allocation, in the same units as ``cost_max``."""
    from .swmmio import M2_PER_FT2
    k = M2_PER_FT2 if net.us_units else 1.0
    return float(sum(float(areas[t].sum()) * k * UNIT_COST[t] for t in LID_TYPES))
