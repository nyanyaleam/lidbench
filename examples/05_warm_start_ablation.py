#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Does biasing the initial design toward high-priority zones help? Needs SWMM.

Every algorithm in the main experiment starts from the same 24 Latin hypercube
points, biased toward high-priority zones. That is an experimental control, but
it is also a confound: if the bias helps one family and hurts another, the
headline ranking is partly a statement about the warm start.

This script runs both arms with the *same* random stream, so they differ only
in the initial sample, and tests the difference with a paired Wilcoxon
signed-rank test.

    python examples/05_warm_start_ablation.py --seeds 5 --evals 80
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import lidbench as lb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", default="theta,zeta,gamma,lancaster")
    ap.add_argument("--optimisers", default="dycors,ga,random")
    ap.add_argument("--evals", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    rows = []
    for net_name in [n.strip() for n in args.networks.split(",")]:
        prob = lb.Problem(net_name)
        for opt in [o.strip() for o in args.optimisers.split(",")]:
            for seed in range(args.seeds):
                for bias in ("priority", "uniform"):
                    r = lb.run(prob, opt, n_evals=args.evals, seed=seed, bias=bias)
                    rows.append(dict(network=net_name, optimiser=opt, seed=seed,
                                     bias=bias, best_f=r.best_f,
                                     gap_pct=float(lb.gap_pct(r.best_f, prob.network))))
                    print(f"{net_name:10s} {opt:8s} seed {seed} {bias:9s}: "
                          f"gap {rows[-1]['gap_pct']:+7.3f}%", flush=True)

    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["network", "optimiser", "seed"],
                          columns="bias", values="gap_pct").reset_index()
    wide["benefit_pp"] = wide["uniform"] - wide["priority"]  # positive = bias helps

    print("\n" + "=" * 70)
    print("MEDIAN BENEFIT OF THE PRIORITY WARM START, PERCENTAGE POINTS OF GAP")
    print("positive = the bias helped; negative = it hurt")
    print("=" * 70)
    print(wide.pivot_table(index="optimiser", columns="network",
                           values="benefit_pp", aggfunc="median").round(3).to_string())

    from scipy.stats import wilcoxon
    print("\nPAIRED WILCOXON SIGNED-RANK, PER OPTIMISER (Holm-corrected)")
    tests = []
    for opt, grp in wide.groupby("optimiser"):
        d = grp["benefit_pp"].to_numpy()
        if np.allclose(d, 0):
            tests.append(dict(optimiser=opt, n=len(d), median_pp=0.0, p_raw=1.0))
            continue
        tests.append(dict(optimiser=opt, n=len(d),
                          median_pp=float(np.median(d)),
                          p_raw=float(wilcoxon(d).pvalue)))
    t = pd.DataFrame(tests)
    t["p_holm"] = lb.holm(t["p_raw"].to_numpy())
    t["significant"] = t["p_holm"] < 0.05
    print(t.round(4).to_string(index=False))
    print("\nIf the bias significantly hurts one family and not another, say so in")
    print("the paper: it is a confound in the headline ranking, not a detail.")


if __name__ == "__main__":
    main()
