# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Published reference results.

A new optimiser can be scored against the same reference designs the paper
used, without re-running the seven baselines. That is the main reason this is a
benchmark rather than a pipeline: the expensive part is already done and
shipped.

``best_known(network)`` returns the best objective value found for a network by
any method over the whole experiment. It is the denominator of every gap
reported in the paper. If your own run beats it, the benchmark will tell you so
rather than clip the value -- a negative gap is a new reference, and worth
reporting.
"""
from __future__ import annotations

from functools import cache
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ._paths import data_dir


@cache
def reference_summary() -> pd.DataFrame:
    """Median gap, tie rate and median objective per (network, optimiser).

    This is Table 2 of the paper. Beta carries three seeds rather than ten, so
    its comparisons cannot reach significance; the table reports its numbers
    anyway and the ``n_seeds`` column says why they are not tested.
    """
    return pd.read_csv(data_dir() / "reference" / "optimiser_summary.csv")


@cache
def reference_runs() -> pd.DataFrame:
    """Per-seed final objectives, where the per-seed table is available.

    The packaged copy carries the final objective of every run. The full
    evaluation history -- every design and every objective value, 7 methods x
    10 seeds x 150 evaluations per network -- is too large to ship inside a
    Python package and lives in the Zenodo archive named in CITATION.cff.
    """
    p = data_dir() / "reference" / "runs.csv"
    if not p.exists():
        raise FileNotFoundError(
            "per-seed reference runs are not packaged with this install; "
            "download them from the Zenodo archive and point LIDBENCH_DATA at it"
        )
    return pd.read_csv(p)


@cache
def _best_known_table() -> Dict[str, float]:
    df = pd.read_csv(data_dir() / "reference" / "best_known.csv")
    return {str(r.network): float(r.best_f) for r in df.itertuples()}


def best_known(network: str, default: Optional[float] = None) -> float:
    """Best objective value found for a network across the whole experiment."""
    table = _best_known_table()
    key = str(network).lower()
    if key in table:
        return table[key]
    if default is not None:
        return float(default)
    raise KeyError(
        f"no reference objective for {network!r}; known: {sorted(table)}"
    )


def score_against_reference(results, *, alpha: float = 0.05) -> pd.DataFrame:
    """Place a new optimiser beside the published baselines.

    Parameters
    ----------
    results
        An iterable of :class:`~lidbench.problem.Result`, typically several
        seeds of one new method on one or more networks.

    Returns
    -------
    DataFrame
        The reference summary for those networks with the new method's rows
        appended and a ``source`` column distinguishing ``"reference"`` from
        ``"new"``, sorted by median gap within each network.

    Notes
    -----
    This compares against *published medians*, which is enough to position a
    method but is not a significance test: a test needs the per-seed reference
    values, which :func:`reference_runs` provides where they are available.
    """
    from .networks import load_network
    from .optimisers import DISPLAY_NAME
    from .scoring import gap_pct, tie_rate

    results = list(results)
    if not results:
        raise ValueError("no results given")

    rows = []
    by = {}
    for r in results:
        by.setdefault((r.network, r.optimiser), []).append(r.best_f)
    for (net_name, opt), vals in by.items():
        net = load_network(net_name)
        gaps = gap_pct(vals, net, f_best=best_known(net_name, default=min(vals)))
        rows.append(dict(
            network=net_name, D=net.D, method=DISPLAY_NAME.get(opt, opt),
            runs=len(vals), median_J=float(np.median(vals)),
            median_gap_pct=float(np.median(gaps)),
            tie_rate=tie_rate(gaps, net.noise_pct), source="new",
        ))
    new = pd.DataFrame(rows)
    ref = reference_summary().copy()
    ref["source"] = "reference"
    nets = set(new["network"])
    out = pd.concat([ref[ref["network"].isin(nets)], new], ignore_index=True)
    return out.sort_values(["network", "median_gap_pct"]).reset_index(drop=True)
