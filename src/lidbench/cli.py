# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Command line interface.

    lidbench info                         # the benchmark table
    lidbench info --network gamma         # one network in detail
    lidbench run gamma dycors --seeds 3   # run and score
    lidbench score results.csv            # score a saved run table
    lidbench reference                    # the published baselines
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import pandas as pd


def _cmd_info(args) -> int:
    from .networks import list_networks, load_network, network_summary
    if args.network:
        net = load_network(args.network)
        print(net)
        print()
        from .problem import Problem
        print(Problem(net).describe())
        return 0
    if not list_networks():
        print("no benchmark data found; set LIDBENCH_DATA or reinstall the package",
              file=sys.stderr)
        return 1
    print(network_summary().to_string(index=False))
    return 0


def _cmd_reference(args) -> int:
    from .reference import reference_summary
    df = reference_summary()
    if args.network:
        df = df[df["network"] == args.network]
    print(df.to_string(index=False))
    return 0


def _cmd_run(args) -> int:
    from .optimisers import run
    from .problem import Problem
    from .scoring import score_runs

    prob = Problem(args.network, lam=args.lam)
    results = []
    for seed in range(args.seeds):
        r = run(prob, args.optimiser, n_evals=args.evals, seed=seed)
        results.append(r)
        print(f"seed {seed}: best J = {r.best_f:.6f} after {r.n_evals} evaluations "
              f"({r.wall_s:.1f} s)", flush=True)
    summary, tests = score_runs(results)
    print()
    print(summary.to_string(index=False))
    if args.out:
        rows = []
        for r in results:
            for i, f in enumerate(r.F):
                rows.append(dict(network=r.network, optimiser=r.optimiser,
                                 seed=r.seed, eval=i, f=float(f)))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")
    return 0


def _cmd_score(args) -> int:
    from .networks import load_network
    from .scoring import gap_pct, pairwise_tests, tie_rate

    df = pd.read_csv(args.table)
    need = {"network", "optimiser", "seed", "f"}
    missing = need - set(df.columns)
    if missing:
        print(f"{args.table} is missing columns: {sorted(missing)}", file=sys.stderr)
        return 1
    best = df.groupby(["network", "optimiser", "seed"])["f"].min().reset_index()
    out = []
    for net_name, grp in best.groupby("network"):
        net = load_network(net_name)
        from .reference import best_known
        ref = best_known(net_name, default=float(grp["f"].min()))
        samples = {k: v["f"].tolist() for k, v in grp.groupby("optimiser")}
        for opt, vals in samples.items():
            gaps = gap_pct(vals, net, f_best=ref)
            out.append(dict(network=net.label, optimiser=opt, n_seeds=len(vals),
                            median_gap_pct=float(pd.Series(gaps).median()),
                            tie_rate=tie_rate(gaps, net.noise_pct),
                            noise_pct=net.noise_pct))
        if len(samples) > 1:
            t = pairwise_tests(samples)
            print(f"\n--- {net.label}: pairwise tests ---")
            print(t.to_string(index=False))
    print()
    print(pd.DataFrame(out).to_string(index=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    p = argparse.ArgumentParser(
        prog="lidbench",
        description="Benchmark and surrogate-assisted optimisation for LID "
                    "allocation in SWMM",
    )
    p.add_argument("--version", action="version", version=f"lidbench {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    i = sub.add_parser("info", help="describe the benchmark")
    i.add_argument("-n", "--network")
    i.set_defaults(func=_cmd_info)

    r = sub.add_parser("reference", help="published baseline results")
    r.add_argument("-n", "--network")
    r.set_defaults(func=_cmd_reference)

    q = sub.add_parser("run", help="run an optimiser and score it")
    q.add_argument("network")
    q.add_argument("optimiser")
    q.add_argument("-e", "--evals", type=int, default=150)
    q.add_argument("-s", "--seeds", type=int, default=1)
    q.add_argument("--lam", type=float, default=0.30)
    q.add_argument("-o", "--out", help="write every evaluation to this CSV")
    q.set_defaults(func=_cmd_run)

    s = sub.add_parser("score", help="score a saved table of runs")
    s.add_argument("table", help="CSV with columns network, optimiser, seed, f")
    s.set_defaults(func=_cmd_score)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        return int(args.func(args))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
