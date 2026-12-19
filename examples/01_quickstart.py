#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The shortest useful session: run one optimiser, score it. Needs SWMM.

    python examples/01_quickstart.py [--network gamma] [--evals 60]
"""
from __future__ import annotations

import argparse

import numpy as np

import lidbench as lb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="gamma", choices=lb.list_networks())
    ap.add_argument("--optimiser", default="dycors", choices=lb.list_optimisers())
    ap.add_argument("--evals", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    prob = lb.Problem(args.network)
    net = prob.network
    print(net)
    print(f"budget: {args.evals} evaluations x {args.seeds} seeds "
          f"= about {args.evals * args.seeds * net.s_per_eval:.0f} s of SWMM\n")

    # the two designs that bracket the decision space
    nothing = prob.evaluate(np.zeros(prob.D))
    everything = prob.evaluate(np.ones(prob.D))
    print(f"no LID at all : J = {nothing['J']:.4f}  "
          f"({nothing['flood_m3']:,.0f} m3 of flooding)")
    print(f"full coverage : J = {everything['J']:.4f}  "
          f"({(1 - everything['flood_frac']) * 100:.1f}% less flooding, "
          f"but at full cost)")
    print("Neither is the answer; that is the point of optimising.\n")

    results = []
    for seed in range(args.seeds):
        r = lb.run(prob, args.optimiser, n_evals=args.evals, seed=seed)
        gap = lb.gap_pct(r.best_f, net)
        print(f"seed {seed}: J = {r.best_f:.6f}   gap = {gap:+.3f}%   "
              f"{'TIE with the best known design' if gap <= net.noise_pct else ''}"
              f"   ({r.wall_s:.0f} s)")
        results.append(r)

    summary, _ = lb.score_runs(results)
    print("\n" + summary.to_string(index=False))
    print(f"\nGamma's noise floor is {net.noise_pct:.2f}%. A gap below that means")
    print("the simulator cannot tell this design from the best one known.")


if __name__ == "__main__":
    main()
