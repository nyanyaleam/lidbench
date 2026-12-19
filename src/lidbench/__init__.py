# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""LIDBench: a benchmark and surrogate-assisted optimisation toolkit for
low impact development (LID) allocation in EPA SWMM.

The package has three layers, and most users need only the first:

1.  **Benchmark.** Six prepared SWMM networks with fixed zoning, buildable-area
    constraints, a cost model, a design storm, per-network simulation windows
    and a *measured numerical noise floor*. See :func:`list_networks`,
    :func:`load_network`, :class:`Problem`.
2.  **Optimisers.** Seven single-objective and two bi-objective algorithms
    behind one interface. See :func:`run`, :func:`list_optimisers`.
3.  **Scoring.** The protocol used in the paper: gap to the best known design,
    tie rate against the noise floor, exact Mann-Whitney U with Holm
    correction, Vargha-Delaney A12, mean rank and the Nemenyi critical
    distance. See :mod:`lidbench.scoring` and :func:`score_runs`.

A minimal session::

    import lidbench as lb

    prob = lb.Problem("gamma")            # 8 zones, D = 24
    res  = lb.run(prob, "dycors", n_evals=150, seed=0)
    print(res.best_f, lb.gap_pct(res.best_f, prob.network))

Evaluating a design requires ``pyswmm``; everything else (zoning, scoring,
storms, the reference tables) works without it.
"""

from .networks import Network, list_networks, load_network, network_summary
from .optimisers import list_optimisers, run
from .problem import Problem, Result
from .reference import reference_runs, reference_summary, score_against_reference
from .scoring import (
    a12,
    gap_pct,
    holm,
    mannwhitney_exact,
    mean_rank,
    nemenyi_cd,
    score_runs,
    tie_rate,
)
from .storms import chicago, design_storm, ensemble

__version__ = "0.1.0"

__all__ = [
    "Network", "Problem", "Result",
    "list_networks", "load_network", "network_summary",
    "list_optimisers", "run",
    "a12", "gap_pct", "holm", "mannwhitney_exact", "mean_rank", "nemenyi_cd",
    "score_runs", "tie_rate",
    "reference_runs", "reference_summary", "score_against_reference",
    "chicago", "design_storm", "ensemble",
    "__version__",
]
