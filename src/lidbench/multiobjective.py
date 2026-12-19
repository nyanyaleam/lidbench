# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Bi-objective allocation: flood volume and cost as separate objectives.

Removing the cost weighting removes the one arbitrary constant in the
single-objective formulation, so the bi-objective arm is how the paper checks
that its ranking does not depend on the choice of lambda.

Two algorithms, matched in budget: ``nsga2``, the field's default, and
``mobo``, a ParEGO-style scalarising Bayesian optimiser that draws a fresh
weight vector each iteration and solves the resulting scalar problem with a
Gaussian process.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .optimisers import N_INITIAL, initial_design, population_size
from .problem import Problem
from .scoring import hypervolume

__all__ = ["nondominated", "crowding_distance", "run_multi", "list_multi_optimisers"]


def nondominated(F: np.ndarray) -> np.ndarray:
    """Boolean mask of the non-dominated rows of ``F`` (minimisation)."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # rows that F[i] dominates: no worse in every objective, better in one
        dominated_by_i = np.all(F[i] <= F, axis=1) & np.any(F[i] < F, axis=1)
        keep[dominated_by_i] = False
        keep[i] = True
    return keep


def _fast_nondominated_sort(F: np.ndarray) -> List[np.ndarray]:
    F = np.asarray(F, dtype=float)
    n = len(F)
    fronts, remaining = [], np.arange(n)
    while remaining.size:
        sub = F[remaining]
        mask = nondominated(sub)
        fronts.append(remaining[mask])
        remaining = remaining[~mask]
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Crowding distance within one front, boundary points set to infinity."""
    F = np.atleast_2d(np.asarray(F, dtype=float))
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for j in range(m):
        order = np.argsort(F[:, j])
        d[order[0]] = d[order[-1]] = np.inf
        span = F[order[-1], j] - F[order[0], j]
        if span < 1e-12:
            continue
        d[order[1:-1]] += (F[order[2:], j] - F[order[:-2], j]) / span
    return d


def _nsga2(prob, n_evals, rng, X0, F0, **kw):
    from .optimisers import _poly_mutate, _sbx
    n_pop = max(8, population_size(prob.D))
    X, F = list(X0), [np.asarray(f, float) for f in F0]
    idx = np.arange(len(F))
    pop = [np.asarray(X0[i], float) for i in idx[:n_pop]]
    pf = [F[i] for i in idx[:n_pop]]
    while len(pop) < n_pop and len(F) < n_evals:
        x = rng.random(prob.D)
        v = prob.evaluate_multi(x)
        X.append(x)
        F.append(v)
        pop.append(x)
        pf.append(v)
    while len(F) < n_evals:
        Fp = np.array(pf)
        fronts = _fast_nondominated_sort(Fp)
        rank = np.empty(len(Fp), dtype=int)
        for r, fr in enumerate(fronts):
            rank[fr] = r
        crowd = np.zeros(len(Fp))
        for fr in fronts:
            crowd[fr] = crowding_distance(Fp[fr])

        def pick(pop=pop, rank=rank, crowd=crowd) -> np.ndarray:
            """Binary tournament on rank, then crowding distance.

            The loop variables are bound as defaults so the closure cannot
            accidentally read a later generation's population.
            """
            a, b = rng.integers(0, len(pop), 2)
            if rank[a] != rank[b]:
                return pop[a] if rank[a] < rank[b] else pop[b]
            return pop[a] if crowd[a] > crowd[b] else pop[b]

        children: List[np.ndarray] = []
        while len(children) < n_pop:
            c1, c2 = _sbx(pick(), pick(), rng)
            children += [_poly_mutate(c1, rng), _poly_mutate(c2, rng)]
        cf = []
        for c in children[:n_pop]:
            if len(F) >= n_evals:
                break
            v = prob.evaluate_multi(c)
            X.append(c)
            F.append(v)
            cf.append(v)
        if not cf:
            break
        merged = pop + children[: len(cf)]
        mf = np.vstack([Fp, np.array(cf)])
        order: List[int] = []
        for fr in _fast_nondominated_sort(mf):
            if len(order) + len(fr) <= n_pop:
                order += list(fr)
            else:
                cd = crowding_distance(mf[fr])
                order += list(fr[np.argsort(-cd)][: n_pop - len(order)])
                break
        pop = [merged[i] for i in order]
        pf = [mf[i] for i in order]
    return np.array(X), np.array(F), {"n_pop": n_pop}


def _mobo(prob, n_evals, rng, X0, F0, **kw):
    """ParEGO: augmented Chebyshev scalarisation with a fresh weight each step."""
    from .optimisers import _fit_gp, _maximise_ei
    X = [np.asarray(x, float) for x in X0]
    F = [np.asarray(f, float) for f in F0]
    lo, hi = np.zeros(prob.D), np.ones(prob.D)
    rho = 0.05
    while len(F) < n_evals:
        Fa = np.array(F)
        span = Fa.max(axis=0) - Fa.min(axis=0)
        span[span < 1e-12] = 1.0
        Z = (Fa - Fa.min(axis=0)) / span
        w = rng.random(Fa.shape[1])
        w = w / w.sum()
        s = np.max(w * Z, axis=1) + rho * (w * Z).sum(axis=1)
        gp = _fit_gp(np.array(X), s, int(rng.integers(1, 2 ** 31)))
        x = _maximise_ei(gp, float(np.min(s)), prob.D, rng, lo, hi)
        X.append(x)
        F.append(prob.evaluate_multi(x))
    return np.array(X), np.array(F), {}


_MULTI: Dict[str, Callable] = {"nsga2": _nsga2, "mobo": _mobo}


def list_multi_optimisers() -> List[str]:
    return list(_MULTI)


def run_multi(prob: Problem | str, optimiser: str, *, n_evals: int = 300,
              seed: int = 0, n_initial: int = N_INITIAL,
              reference: Tuple[float, float] = (1.0, 1.0),
              options: Optional[dict] = None):
    """Run a bi-objective optimiser and return ``(X, F, info)``.

    ``info`` carries the non-dominated mask and the final hypervolume against
    ``reference``, which defaults to ``(1, 1)``: the no-LID design at zero cost.
    """
    from .problem import load_network  # noqa: F401  (keeps the import graph obvious)
    if isinstance(prob, str):
        prob = Problem(prob)
    key = str(optimiser).lower()
    if key not in _MULTI:
        raise KeyError(f"unknown bi-objective optimiser {optimiser!r}; "
                       f"available: {list_multi_optimisers()}")
    rng = np.random.default_rng(seed)
    X0 = initial_design(prob, n_initial, seed=seed)
    F0 = [prob.evaluate_multi(x) for x in X0]
    X, F, meta = _MULTI[key](prob, n_evals, rng, list(X0), F0, **(options or {}))
    F = np.atleast_2d(np.asarray(F, dtype=float))
    mask = nondominated(F)
    info = dict(meta or {})
    info.update(network=prob.network.name, optimiser=key, seed=int(seed),
                nondominated=mask, hypervolume=hypervolume(F[mask], reference))
    return np.asarray(X, dtype=float), F, info
