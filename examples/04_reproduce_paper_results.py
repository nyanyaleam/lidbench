#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Reproduce the paper's single-objective experiment. Needs SWMM.

    python examples/04_reproduce_paper_results.py --networks cheap   # ~20 min
    python examples/04_reproduce_paper_results.py --networks all     # ~50 h

``--networks all`` is dominated by Beta, whose 18.5 s per evaluation makes even
its reduced budget of 50 evaluations by 3 seeds take about 46 minutes per
method. Results are written incrementally, so the run can be interrupted and
resumed with --resume.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import lidbench as lb

# the paper's budgets: Beta is reduced because of its evaluation cost
BUDGET = {"beta": dict(evals=50, seeds=3)}
DEFAULT = dict(evals=150, seeds=10)
CHEAP = ["theta", "zeta", "lancaster", "gamma"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--networks", default="cheap",
                    help="'all', 'cheap', or a comma-separated list")
    ap.add_argument("--optimisers", default=",".join(lb.list_optimisers()))
    ap.add_argument("--evals", type=int, default=None, help="override the budget")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/paper_runs.csv"))
    ap.add_argument("--resume", action="store_true",
                    help="skip (network, optimiser, seed) triples already in --out")
    args = ap.parse_args()

    if args.networks == "all":
        networks = lb.list_networks()
    elif args.networks == "cheap":
        networks = [n for n in CHEAP if n in lb.list_networks()]
    else:
        networks = [n.strip() for n in args.networks.split(",")]
    optimisers = [o.strip() for o in args.optimisers.split(",")]

    done = set()
    rows = []
    if args.resume and args.out.exists():
        prev = pd.read_csv(args.out)
        rows = prev.to_dict("records")
        done = {(r["network"], r["optimiser"], r["seed"]) for r in rows}
        print(f"resuming: {len(done)} runs already done")

    total_s = 0.0
    for net_name in networks:
        net = lb.load_network(net_name)
        budget = dict(DEFAULT, **BUDGET.get(net_name, {}))
        n_evals = args.evals or budget["evals"]
        n_seeds = args.seeds or budget["seeds"]
        est = len(optimisers) * n_evals * n_seeds * net.s_per_eval
        total_s += est
        print(f"\n{net.label}: {len(optimisers)} methods x {n_seeds} seeds x "
              f"{n_evals} evals ~ {est / 60:.0f} min of SWMM", flush=True)

        prob = lb.Problem(net)
        for opt in optimisers:
            for seed in range(n_seeds):
                if (net_name, opt, seed) in done:
                    continue
                t0 = time.perf_counter()
                try:
                    r = lb.run(prob, opt, n_evals=n_evals, seed=seed)
                except ImportError as exc:
                    print(f"  {opt}: skipped ({exc})", flush=True)
                    break
                rows.append(dict(network=net_name, optimiser=opt, seed=seed,
                                 D=net.D, n_evals=r.n_evals, best_f=r.best_f,
                                 gap_pct=float(lb.gap_pct(r.best_f, net)),
                                 wall_s=round(time.perf_counter() - t0, 2)))
                args.out.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)
                print(f"  {opt:8s} seed {seed}: J={r.best_f:.6f} "
                      f"gap={rows[-1]['gap_pct']:+7.3f}%  "
                      f"{rows[-1]['wall_s']:.0f} s", flush=True)

    if not rows:
        print("nothing ran", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    print("\n" + "=" * 70)
    print("MEDIAN GAP TO THE BEST KNOWN DESIGN (%)")
    print("=" * 70)
    pivot = df.pivot_table(index="optimiser", columns="network",
                           values="gap_pct", aggfunc="median")
    print(pivot.round(2).to_string())
    print("\nMEAN RANK (1.0 = best on every network)")
    print(lb.mean_rank(pivot.T).round(2).to_string())
    print(f"\nNemenyi critical distance: "
          f"{lb.nemenyi_cd(len(pivot), pivot.shape[1]):.2f} rank positions")

    print("\nTIE RATE AGAINST EACH NETWORK'S NOISE FLOOR")
    tie = (df.assign(tie=lambda d: d.apply(
            lambda r: r["gap_pct"] <= lb.load_network(r["network"]).noise_pct, axis=1))
             .pivot_table(index="optimiser", columns="network", values="tie"))
    print(tie.round(2).to_string())

    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
