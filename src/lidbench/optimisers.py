# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Seven single-objective optimisers behind one interface.

Each receives the same objective, dimensionality, evaluation budget, random
stream and initial design, and returns when the budget is exhausted. They fall
into three families.

*Uniform sampling.* ``random`` draws designs independently and uniformly from
the box. It is not a competitor but the reference against which any search must
justify itself: an optimiser that cannot beat uniform sampling at a given
budget is not performing optimisation at that budget.

*Evolutionary and population-based.* ``ga`` is real-coded with tournament
selection, simulated binary crossover and polynomial mutation; ``pso`` is
canonical particle swarm; ``cmaes`` adapts a full covariance matrix.

*Surrogate-assisted.* ``bogp`` is Bayesian optimisation with a Matern-5/2
Gaussian process and expected improvement; ``turbo`` confines that Gaussian
process to a trust region; ``dycors`` fits a cubic radial basis function
interpolant and perturbs a decaying subset of coordinates around the incumbent.

All settings are published defaults, not per-network tuning. Tuning one
algorithm and not the others is the most common way a benchmark comparison is
biased, and tuning all of them would consume a budget far larger than the
comparison itself.
"""
from __future__ import annotations

import time
import warnings
from typing import Callable, Dict, List, Optional

import numpy as np

from .problem import Problem, Result

__all__ = ["list_optimisers", "run", "initial_design", "population_size"]

# --------------------------------------------------------------------------
# shared pieces
# --------------------------------------------------------------------------

#: Size of the shared initial design of experiments.
N_INITIAL = 24


def population_size(D: int) -> int:
    """Population for the population-based methods: ``min(20, 4 + floor(3 ln D))``."""
    return int(min(20, 4 + int(np.floor(3 * np.log(max(D, 2))))))


def _lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Latin hypercube sample in the unit box, without scipy's qmc."""
    cut = np.linspace(0, 1, n + 1)
    u = rng.random((n, d))
    lo, hi = cut[:n, None], cut[1:, None]
    pts = lo + u * (hi - lo)
    for j in range(d):
        pts[:, j] = pts[rng.permutation(n), j]
    return pts


def initial_design(prob: Problem, n: int = N_INITIAL, *, seed: int = 0,
                   bias: str = "priority") -> np.ndarray:
    """The shared starting sample, identical for every optimiser.

    Parameters
    ----------
    bias
        ``"priority"`` biases coverage upward in high-priority zones, which is
        the paper's experimental control; ``"uniform"`` is the unbiased Latin
        hypercube used as the control arm of the warm-start ablation.

    Notes
    -----
    Giving every algorithm the same starting sample means no algorithm is
    advantaged by a better starting point. The bias is a control, not a
    contribution: whether it helps or hinders a given algorithm is a separate
    question that the ablation in ``examples/05_warm_start_ablation.py``
    addresses.
    """
    rng = np.random.default_rng(seed)
    X = _lhs(n, prob.D, rng)
    if bias == "uniform":
        return X
    if bias != "priority":
        raise ValueError(f"bias must be 'priority' or 'uniform', got {bias!r}")

    from .priority import priority_from_design
    net = prob.network
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the few-zone warning is expected here
        pri = priority_from_design(net.design, net.zones)
    p = pri["priority"].to_numpy(dtype=float)
    if p.max() - p.min() < 1e-12:
        return X
    p = (p - p.min()) / (p.max() - p.min())
    # shift coverage toward high-priority zones, leaving the sample inside the box
    shift = np.repeat(0.25 * (p - 0.5), 3)[: prob.D]
    return np.clip(X + shift[None, :], 0.0, 1.0)


def _evaluate_all(prob: Problem, X: np.ndarray) -> np.ndarray:
    return np.array([prob(x) for x in np.atleast_2d(X)], dtype=float)


# --------------------------------------------------------------------------
# uniform sampling
# --------------------------------------------------------------------------

def _random(prob, n_evals, rng, X0, F0, **kw):
    X, F = list(X0), list(F0)
    while len(F) < n_evals:
        x = rng.random(prob.D)
        X.append(x)
        F.append(prob(x))
    return np.array(X), np.array(F), {}


# --------------------------------------------------------------------------
# evolutionary and population-based
# --------------------------------------------------------------------------

def _tournament(F: np.ndarray, k: int, rng) -> int:
    cand = rng.integers(0, len(F), size=k)
    return int(cand[np.argmin(F[cand])])


def _sbx(p1, p2, rng, eta=15.0):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, 0, 1), np.clip(c2, 0, 1)


def _poly_mutate(x, rng, eta=20.0, p=None):
    p = 1.0 / len(x) if p is None else p
    y = x.copy()
    for i in range(len(x)):
        if rng.random() >= p:
            continue
        u = rng.random()
        if u < 0.5:
            d = (2 * u) ** (1 / (eta + 1)) - 1
        else:
            d = 1 - (2 * (1 - u)) ** (1 / (eta + 1))
        y[i] = np.clip(y[i] + d, 0, 1)
    return y


def _ga(prob, n_evals, rng, X0, F0, **kw):
    n_pop = population_size(prob.D)
    X, F = list(X0), list(F0)
    order = np.argsort(F0)[:n_pop]
    pop = [np.asarray(X0[i], float) for i in order]
    pf = [float(F0[i]) for i in order]
    while len(pop) < n_pop:
        x = rng.random(prob.D)
        pop.append(x)
        pf.append(prob(x))
        X.append(x)
        F.append(pf[-1])
        if len(F) >= n_evals:
            break
    pf_arr = np.array(pf)
    while len(F) < n_evals:
        children: List[np.ndarray] = []
        while len(children) < n_pop:
            a = pop[_tournament(pf_arr, 2, rng)]
            b = pop[_tournament(pf_arr, 2, rng)]
            c1, c2 = _sbx(a, b, rng)
            children += [_poly_mutate(c1, rng), _poly_mutate(c2, rng)]
        children = children[:n_pop]
        cf = []
        for c in children:
            if len(F) >= n_evals:
                break
            v = prob(c)
            X.append(c)
            F.append(v)
            cf.append(v)
        if not cf:
            break
        # elitist (mu + lambda) survival
        merged = pop[: len(pf_arr)] + children[: len(cf)]
        mf = np.concatenate([pf_arr, np.array(cf)])
        keep = np.argsort(mf)[:n_pop]
        pop = [merged[i] for i in keep]
        pf_arr = mf[keep]
    return np.array(X), np.array(F), {"n_pop": n_pop}


def _pso(prob, n_evals, rng, X0, F0, w=0.729, c1=1.494, c2=1.494, **kw):
    n_pop = population_size(prob.D)
    X, F = list(X0), list(F0)
    order = np.argsort(F0)[:n_pop]
    pos = np.array([X0[i] for i in order], dtype=float)
    val = np.array([F0[i] for i in order], dtype=float)
    while len(pos) < n_pop:
        x = rng.random(prob.D)
        v = prob(x)
        X.append(x)
        F.append(v)
        pos = np.vstack([pos, x])
        val = np.append(val, v)
        if len(F) >= n_evals:
            break
    vel = rng.uniform(-0.1, 0.1, pos.shape)
    pbest, pbest_f = pos.copy(), val.copy()
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g].copy(), float(pbest_f[g])
    while len(F) < n_evals:
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        vel = np.clip(vel, -0.5, 0.5)
        pos = np.clip(pos + vel, 0.0, 1.0)
        for i in range(len(pos)):
            if len(F) >= n_evals:
                break
            v = prob(pos[i])
            X.append(pos[i].copy())
            F.append(v)
            if v < pbest_f[i]:
                pbest[i], pbest_f[i] = pos[i].copy(), v
            if v < gbest_f:
                gbest, gbest_f = pos[i].copy(), v
    return np.array(X), np.array(F), {"n_pop": n_pop}


def _cmaes(prob, n_evals, rng, X0, F0, sigma0=0.25, **kw):
    try:
        import cma
    except ImportError as exc:
        raise ImportError(
            "the 'cmaes' optimiser needs the cma package: pip install 'lidbench[cmaes]'"
        ) from exc
    X, F = list(X0), list(F0)
    x0 = np.asarray(X0[int(np.argmin(F0))], dtype=float)
    es = cma.CMAEvolutionStrategy(
        list(x0), sigma0,
        {"bounds": [0, 1], "seed": int(rng.integers(1, 2 ** 31)),
         "popsize": population_size(prob.D), "verbose": -9},
    )
    while len(F) < n_evals and not es.stop():
        cand = es.ask()
        vals = []
        for c in cand:
            if len(F) >= n_evals:
                vals.append(float(np.max(F)))  # pad; not recorded
                continue
            v = prob(c)
            X.append(np.asarray(c, float))
            F.append(v)
            vals.append(v)
        es.tell(cand, vals)
    return np.array(X), np.array(F), {}


# --------------------------------------------------------------------------
# surrogate-assisted
# --------------------------------------------------------------------------

def _fit_gp(X, F, seed):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    d = X.shape[1]
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-6, (1e-10, 1e-1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(X, F)
    return gp


def _expected_improvement(gp, Xc, f_best, xi=0.01):
    from scipy.stats import norm
    mu, sd = gp.predict(Xc, return_std=True)
    sd = np.maximum(sd, 1e-12)
    z = (f_best - xi - mu) / sd
    return (f_best - xi - mu) * norm.cdf(z) + sd * norm.pdf(z)


def _maximise_ei(gp, f_best, D, rng, lo, hi, n_starts=10, n_raw=2000):
    from scipy.optimize import minimize
    raw = lo + (hi - lo) * rng.random((n_raw, D))
    ei = _expected_improvement(gp, raw, f_best)
    starts = raw[np.argsort(-ei)[:n_starts]]
    best_x, best_v = starts[0], -float(ei.max())
    bounds = list(zip(lo, hi))
    for s in starts:
        res = minimize(lambda z: -float(_expected_improvement(gp, z[None, :], f_best)[0]),
                       s, bounds=bounds, method="L-BFGS-B")
        if res.fun < best_v:
            best_v, best_x = float(res.fun), np.clip(res.x, lo, hi)
    return best_x


def _bogp(prob, n_evals, rng, X0, F0, **kw):
    X, F = list(np.asarray(X0, float)), list(np.asarray(F0, float))
    lo, hi = np.zeros(prob.D), np.ones(prob.D)
    while len(F) < n_evals:
        gp = _fit_gp(np.array(X), np.array(F), int(rng.integers(1, 2 ** 31)))
        x = _maximise_ei(gp, float(np.min(F)), prob.D, rng, lo, hi)
        X.append(x)
        F.append(prob(x))
    return np.array(X), np.array(F), {}


def _turbo(prob, n_evals, rng, X0, F0, l_init=0.8, l_min=2 ** -7, l_max=1.6,
           succ_tol=3, fail_tol=None, **kw):
    D = prob.D
    fail_tol = int(np.ceil(D / 2)) if fail_tol is None else int(fail_tol)
    X, F = list(np.asarray(X0, float)), list(np.asarray(F0, float))
    Xtr, Ftr = list(X), list(F)
    L, n_succ, n_fail = l_init, 0, 0
    lo_box, hi_box = np.zeros(D), np.ones(D)
    while len(F) < n_evals:
        gp = _fit_gp(np.array(Xtr), np.array(Ftr), int(rng.integers(1, 2 ** 31)))
        centre = np.asarray(Xtr[int(np.argmin(Ftr))], float)
        # anisotropic trust region, scaled by the fitted length scales
        try:
            ls = np.atleast_1d(gp.kernel_.k1.k2.length_scale).astype(float)
            w = ls / np.prod(ls) ** (1.0 / len(ls))
            w = np.clip(w, 1e-2, 1e2)
        except Exception:  # pragma: no cover - kernel layout fallback
            w = np.ones(D)
        half = 0.5 * L * w / np.mean(w)
        lo = np.clip(centre - half, lo_box, hi_box)
        hi = np.clip(centre + half, lo_box, hi_box)
        f_best = float(np.min(Ftr))
        x = _maximise_ei(gp, f_best, D, rng, lo, hi)
        v = prob(x)
        X.append(x)
        F.append(v)
        Xtr.append(x)
        Ftr.append(v)
        if v < f_best - 1e-3 * abs(f_best):
            n_succ, n_fail = n_succ + 1, 0
        else:
            n_succ, n_fail = 0, n_fail + 1
        if n_succ >= succ_tol:
            L, n_succ = min(l_max, 2.0 * L), 0
        if n_fail >= fail_tol:
            L, n_fail = L / 2.0, 0
        if L < l_min:  # restart the region from a fresh sample
            L = l_init
            n_restart = min(max(4, D // 2), max(1, n_evals - len(F)))
            if n_restart > 0:
                Xr = _lhs(n_restart, D, rng)
                Fr = []
                for xr in Xr:
                    if len(F) >= n_evals:
                        break
                    vr = prob(xr)
                    X.append(xr)
                    F.append(vr)
                    Fr.append(vr)
                Xtr, Ftr = list(Xr[: len(Fr)]), list(Fr)
                if not Ftr:
                    break
    return np.array(X), np.array(F), {}


def _dycors(prob, n_evals, rng, X0, F0, n_cand=None, **kw):
    """DYCORS-LMSRBF with a cubic radial basis function interpolant."""
    from scipy.interpolate import RBFInterpolator

    D = prob.D
    n_cand = int(min(500 * D, 5000)) if n_cand is None else int(n_cand)
    X = list(np.asarray(X0, float))
    F = list(np.asarray(F0, float))
    n0 = len(F)
    sigma = 0.2
    n_succ = n_fail = 0
    succ_tol, fail_tol = 3, max(5, D)
    weight_cycle = np.array([0.30, 0.50, 0.80, 0.95])
    step = 0
    while len(F) < n_evals:
        Xa, Fa = np.array(X), np.array(F)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                surrogate = RBFInterpolator(Xa, Fa, kernel="cubic", degree=1,
                                            smoothing=1e-8)

            def predict(Z, _s=surrogate):
                return np.asarray(_s(Z), dtype=float)
        except Exception:  # pragma: no cover - degenerate design matrix
            def predict(Z, _mean=float(np.mean(Fa))):
                return np.full(len(Z), _mean)

        # perturbation probability: starts near min(20/D, 1), decays to ~0
        budget_left = max(n_evals - n0, 1)
        frac = min(1.0, max(0.0, (len(F) - n0) / budget_left))
        p_sel = min(20.0 / D, 1.0) * (1.0 - np.log(1 + frac * (np.e - 1)))
        p_sel = float(np.clip(p_sel, 1.0 / D, 1.0))

        centre = Xa[int(np.argmin(Fa))]
        mask = rng.random((n_cand, D)) < p_sel
        empty = ~mask.any(axis=1)
        if empty.any():
            mask[empty, rng.integers(0, D, size=int(empty.sum()))] = True
        cand = np.repeat(centre[None, :], n_cand, axis=0)
        cand = np.where(mask, cand + sigma * rng.normal(size=(n_cand, D)), cand)
        cand = np.clip(cand, 0.0, 1.0)

        s = predict(cand)
        s_rng = s.max() - s.min()
        s_norm = (s - s.min()) / s_rng if s_rng > 1e-12 else np.zeros(len(s))
        from scipy.spatial.distance import cdist
        dmin = cdist(cand, Xa).min(axis=1)
        d_rng = dmin.max() - dmin.min()
        d_norm = (dmin.max() - dmin) / d_rng if d_rng > 1e-12 else np.zeros(len(dmin))
        wv = weight_cycle[step % len(weight_cycle)]
        score = wv * s_norm + (1.0 - wv) * d_norm
        x = cand[int(np.argmin(score))]

        f_best = float(np.min(Fa))
        v = prob(x)
        X.append(x)
        F.append(v)
        step += 1
        if v < f_best - 1e-3 * abs(f_best):
            n_succ, n_fail = n_succ + 1, 0
        else:
            n_succ, n_fail = 0, n_fail + 1
        if n_succ >= succ_tol:
            sigma, n_succ = min(0.4, 2.0 * sigma), 0
        if n_fail >= fail_tol:
            sigma, n_fail = max(0.01, sigma / 2.0), 0
    return np.array(X), np.array(F), {"n_cand": n_cand}


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

_REGISTRY: Dict[str, Callable] = {
    "random": _random,
    "ga": _ga,
    "pso": _pso,
    "cmaes": _cmaes,
    "bogp": _bogp,
    "turbo": _turbo,
    "dycors": _dycors,
}

#: Display names used in the paper's figures.
DISPLAY_NAME = {"random": "Random", "ga": "GA", "pso": "PSO", "cmaes": "CMA-ES",
                "bogp": "BO-GP", "turbo": "TuRBO", "dycors": "DYCORS"}


def list_optimisers() -> List[str]:
    """Names of the registered single-objective optimisers."""
    return list(_REGISTRY)


def register(name: str, fn: Callable) -> None:
    """Add an optimiser to the registry.

    ``fn(prob, n_evals, rng, X0, F0, **kw)`` must return ``(X, F, meta)`` with
    ``len(F) == n_evals``, having called ``prob(x)`` exactly ``n_evals`` times
    in total including the initial design. See
    ``examples/02_add_your_own_optimiser.py``.
    """
    if not callable(fn):
        raise TypeError("fn must be callable")
    _REGISTRY[str(name).lower()] = fn


def run(prob: Problem | str, optimiser: str, *, n_evals: int = 150, seed: int = 0,
        n_initial: int = N_INITIAL, bias: str = "priority",
        options: Optional[dict] = None) -> Result:
    """Run one optimiser on one problem for one seed.

    Parameters
    ----------
    prob
        A :class:`~lidbench.problem.Problem` or a network name.
    optimiser
        One of :func:`list_optimisers`.
    n_evals
        Total SWMM evaluations, including the initial design. The paper uses
        150 for five networks and 50 for Beta, whose evaluation cost is 250
        times the cheapest network's.
    seed
        Controls both the initial design and the algorithm's own random stream,
        so a ``(network, optimiser, seed)`` triple reproduces exactly.

    Returns
    -------
    Result
        Every design evaluated and its objective, in evaluation order.
    """
    if isinstance(prob, str):
        prob = Problem(prob)
    key = str(optimiser).lower()
    if key not in _REGISTRY:
        raise KeyError(f"unknown optimiser {optimiser!r}; available: {list_optimisers()}")
    if n_evals < n_initial:
        raise ValueError(f"n_evals={n_evals} is below the initial design size {n_initial}")

    rng = np.random.default_rng(seed)
    X0 = initial_design(prob, n_initial, seed=seed, bias=bias)
    t0 = time.perf_counter()
    F0 = _evaluate_all(prob, X0)
    X, F, meta = _REGISTRY[key](prob, n_evals, rng, X0, F0, **(options or {}))
    wall = time.perf_counter() - t0

    X = np.atleast_2d(np.asarray(X, dtype=float))[:n_evals]
    F = np.asarray(F, dtype=float).ravel()[:n_evals]
    meta = dict(meta or {})
    meta.update(bias=bias, n_initial=n_initial, lam=prob.lam)
    return Result(network=prob.network.name, optimiser=key, seed=int(seed),
                  n_evals=int(len(F)), X=X, F=F, wall_s=wall, meta=meta)
