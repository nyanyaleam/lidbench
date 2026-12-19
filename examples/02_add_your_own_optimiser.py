#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Register a new optimiser and place it beside the published baselines.

The contract is three rules: spend exactly n_evals calls of prob(x) including
the initial design, keep designs inside the unit box, return (X, F, meta).

    python examples/02_add_your_own_optimiser.py [--evals 60] [--seeds 3]
"""
from __future__ import annotations

import argparse

import numpy as np

import lidbench as lb
from lidbench.optimisers import register


def coordinate_descent(prob, n_evals, rng, X0, F0, step=0.2, **kw):
    """A deliberately simple baseline: perturb one coordinate at a time.

    Keeps the best design found and tries a single coordinate at a time, moving
    there if it improves and shrinking the step when a full sweep fails. It is
    not a good method -- it is here to show the interface, and to give you
    something to beat.
    """
    X = list(np.asarray(X0, dtype=float))
    F = list(np.asarray(F0, dtype=float))
    best = X[int(np.argmin(F))].copy()
    best_f = float(np.min(F))
    coord, sweep_improved = 0, False

    while len(F) < n_evals:
        direction = 1.0 if rng.random() < 0.5 else -1.0
        trial = best.copy()
        trial[coord] = np.clip(trial[coord] + direction * step, 0.0, 1.0)
        f = prob(trial)
        X.append(trial)
        F.append(f)
        if f < best_f:
            best, best_f, sweep_improved = trial, f, True
        coord += 1
        if coord >= prob.D:                 # end of a sweep
            coord = 0
            if not sweep_improved:
                step = max(step / 2.0, 1e-3)
            sweep_improved = False

    return np.array(X), np.array(F), {"final_step": step}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="gamma", choices=lb.list_networks())
    ap.add_argument("--evals", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    register("coordinate_descent", coordinate_descent)
    print("registered optimisers:", lb.list_optimisers(), "\n")

    prob = lb.Problem(args.network)
    runs = [lb.run(prob, "coordinate_descent", n_evals=args.evals, seed=s)
            for s in range(args.seeds)]
    for r in runs:
        print(f"seed {r.seed}: J = {r.best_f:.6f} "
              f"(gap {lb.gap_pct(r.best_f, prob.network):+.2f}%)")

    print("\nplaced beside the published baselines:")
    table = lb.score_against_reference(runs)
    print(table.round(4).to_string(index=False))
    print("\nThe reference rows come from 10 seeds at 150 evaluations "
          f"(Beta: 3 at 50);\nyours from {args.seeds} at {args.evals}. "
          "Match the budget before drawing a conclusion.")


if __name__ == "__main__":
    main()
