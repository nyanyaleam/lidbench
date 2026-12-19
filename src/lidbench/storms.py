# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Design storm and rainfall ensemble.

The benchmark evaluates every candidate design against one 2 h Chicago
hyetograph of 110 mm at a 5 min step. That depth is not an assumption: it was
chosen by sweeping depth from 20 to 160 mm and keeping the only depth at which
all six networks sit inside the responsive band, with maximum achievable flood
reduction between 29.2% and 46.1%. Below about 50 mm several networks reach
complete flood elimination and the objective saturates, so every sufficiently
large design scores the same; above about 130 mm achievable reduction falls
below 20% everywhere and the allocation decision stops mattering.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from ._paths import data_dir

#: Depth in mm of the benchmark design storm.
DESIGN_DEPTH_MM = 110.0
#: Duration in hours of the benchmark design storm.
DESIGN_DURATION_H = 2.0
#: Time step in minutes.
DESIGN_DT_MIN = 5


def chicago(depth_mm: float, duration_h: float = DESIGN_DURATION_H,
            dt_min: int = DESIGN_DT_MIN, *, r: float = 0.40,
            b: float = 0.75, c: float = 8.0) -> np.ndarray:
    """Chicago hyetograph as intensity in mm/h.

    Parameters
    ----------
    depth_mm
        Total rainfall depth. The returned series is rescaled so that it
        integrates exactly to this depth.
    duration_h, dt_min
        Storm duration and time step.
    r
        Relative position of the peak within the storm, 0.40 here.
    b, c
        Shape parameters of the underlying intensity-duration relation.

    Returns
    -------
    ndarray
        Intensity in mm/h, length ``duration_h * 60 / dt_min``.
    """
    n = int(round(duration_h * 60 / dt_min))
    t = (np.arange(n) + 0.5) * dt_min
    tp = r * duration_h * 60
    tb = np.where(t <= tp, (tp - t) / max(r, 1e-9), (t - tp) / max(1 - r, 1e-9))
    i = ((1 - b) * tb + c) / (tb + c) ** (1 + b)
    return i / (i.sum() * dt_min / 60.0) * depth_mm


def design_storm() -> np.ndarray:
    """The benchmark design storm: 2 h Chicago, 110 mm, 5 min step."""
    return chicago(DESIGN_DEPTH_MM, DESIGN_DURATION_H, DESIGN_DT_MIN)


def ensemble() -> Tuple[np.ndarray, pd.DataFrame]:
    """Load the 32-member Sobol rainfall ensemble.

    Returns
    -------
    members : ndarray, shape (32, n_steps)
        Intensity in mm/h for each member.
    index : DataFrame
        Depth, duration, relative peak position and peak intensity per member.

    Notes
    -----
    The ensemble varies depth, duration and peak position over a Sobol
    sequence, which fills the three-dimensional storm space more evenly at 32
    members than independent random draws would. It is used *after*
    optimisation, to turn a single-storm design into a reliability statement;
    the optimisation itself sees only the design storm.
    """
    d = data_dir() / "storms"
    idx = pd.read_csv(d / "ensemble_index.csv")
    files = sorted(d.glob("storm_*.npy"))
    if not files:
        raise FileNotFoundError(f"no ensemble members found under {d}")
    members = np.stack([np.load(f) for f in files])
    return members, idx
