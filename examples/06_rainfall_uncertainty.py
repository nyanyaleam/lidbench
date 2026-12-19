#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Turn a single-storm design into a reliability statement. Needs SWMM.

A design optimised against one storm is not yet an answer to "how often does
this meet the target". Flood response across the ensemble is design-dependent
in its *variance*, not only its mean, so a constant-variance model understates
how much the uncertainty itself depends on how much is built.

    python examples/06_rainfall_uncertainty.py --levels 8
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import lidbench as lb
from lidbench.uncertainty import MLHGP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="gamma", choices=lb.list_networks())
    ap.add_argument("--levels", type=int, default=8,
                    help="uniform coverage levels between 0 and 1")
    ap.add_argument("--members", type=int, default=16,
                    help="ensemble members to use (max 32)")
    ap.add_argument("--target", type=float, default=0.70,
                    help="design target, as a fraction of no-LID flooding")
    args = ap.parse_args()

    members, index = lb.ensemble()
    members = members[: args.members]
    print(f"{len(members)} ensemble members, depths "
          f"{index['depth_mm'].min():.0f}-{index['depth_mm'].max():.0f} mm"
          if "depth_mm" in index.columns else f"{len(members)} ensemble members")

    prob = lb.Problem(args.network)
    levels = np.linspace(0.0, 1.0, args.levels)

    X, Y = [], []
    for c in levels:
        x = np.full(prob.D, c)
        row = []
        for m, intensity in enumerate(members):
            prob.set_storm(intensity, label=f"member {m}")
            row.append(prob.evaluate(x)["flood_frac"])
        X.append(x)
        Y.append(row)
        print(f"coverage {c:.2f}: mean {np.mean(row):.4f}  sd {np.std(row, ddof=1):.4f}",
              flush=True)

    X, Y = np.array(X), np.array(Y)

    mlh = MLHGP(seed=0).fit(X, Y)
    mu, sd = mlh.predict(X)
    obs_sd = Y.std(axis=1, ddof=1)

    from scipy.stats import spearmanr
    rho = spearmanr(sd, obs_sd).statistic
    print("\n" + "=" * 70)
    print("HETEROSCEDASTIC FIT")
    print("=" * 70)
    print(pd.DataFrame({"coverage": levels, "observed_mean": Y.mean(axis=1),
                        "observed_sd": obs_sd, "predicted_sd": sd}).round(4)
          .to_string(index=False))
    print(f"\nrank correlation, predicted vs observed spread: {rho:+.2f}")
    print(f"calibration ratio (observed/predicted): {mlh.calibration_:.2f}")
    if mlh.calibration_ > 1:
        print(f"  -> over-confident: widen the bands by about "
              f"{(mlh.calibration_ - 1) * 100:.0f}% before quoting them")

    print(f"\nPROBABILITY OF MEETING A TARGET OF {args.target:.0%} OF NO-LID FLOODING")
    p = mlh.probability_below(X, args.target)
    for c, pi in zip(levels, p):
        print(f"  coverage {c:.2f}: {pi:.1%}")
    print("\nThis is the form a design decision needs. It is not a deterministic")
    print("function of coverage, which is exactly what a single-storm run hides.")


if __name__ == "__main__":
    main()
