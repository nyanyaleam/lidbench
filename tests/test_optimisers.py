# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Optimisers must honour the contract, with or without SWMM.

These use a cheap analytic stand-in for the simulator, so the whole suite runs
in seconds. The SWMM-backed checks live in ``test_integration.py``.
"""
import numpy as np
import pytest

import lidbench as lb
from lidbench.optimisers import initial_design, population_size, register, run


class FakeProblem:
    """A Problem-shaped object whose objective is a shifted sphere."""

    def __init__(self, D=6, network="theta"):
        self._D = D
        self.network = lb.load_network(network)
        self.lam = 0.3
        self.calls = 0
        self.opt = np.full(D, 0.3)

    @property
    def D(self):
        return self._D

    @property
    def bounds(self):
        return np.zeros(self._D), np.ones(self._D)

    def __call__(self, x):
        self.calls += 1
        return float(np.sum((np.asarray(x, float) - self.opt) ** 2))

    def evaluate_multi(self, x):
        x = np.asarray(x, float)
        return np.array([float(np.mean(x)), float(1 - np.mean(x))])


def test_population_size_rule():
    assert population_size(6) == 9       # 4 + floor(3 ln 6) = 4 + 5
    assert population_size(24) == 13     # 4 + floor(3 ln 24) = 4 + 9
    assert population_size(1000) == 20   # capped


@pytest.mark.parametrize("opt", ["random", "ga", "pso", "bogp", "turbo", "dycors"])
def test_budget_is_respected_exactly(opt):
    prob = FakeProblem(D=6)
    res = run(prob, opt, n_evals=30, seed=0, n_initial=10)
    assert res.n_evals == 30
    assert len(res.F) == 30
    assert res.X.shape == (30, 6)
    assert prob.calls == 30, "an optimiser must not spend hidden evaluations"


@pytest.mark.parametrize("opt", ["random", "ga", "pso", "bogp", "turbo", "dycors"])
def test_designs_stay_inside_the_box(opt):
    res = run(FakeProblem(D=6), opt, n_evals=30, seed=0, n_initial=10)
    assert res.X.min() >= -1e-9 and res.X.max() <= 1 + 1e-9


@pytest.mark.parametrize("opt", ["random", "ga", "pso", "bogp", "turbo", "dycors"])
def test_runs_are_reproducible(opt):
    a = run(FakeProblem(D=6), opt, n_evals=30, seed=3, n_initial=10)
    b = run(FakeProblem(D=6), opt, n_evals=30, seed=3, n_initial=10)
    assert a.best_f == pytest.approx(b.best_f)
    np.testing.assert_allclose(a.F, b.F)


def _median_best(opt, budget=60, n0=10, seeds=3):
    return float(np.median([
        run(FakeProblem(D=6), opt, n_evals=budget, seed=s, n_initial=n0).best_f
        for s in range(seeds)
    ]))


@pytest.mark.parametrize("opt", ["pso", "bogp", "turbo", "dycors"])
def test_search_beats_uniform_sampling_on_a_smooth_problem(opt):
    """Uniform sampling is the floor any search must clear.

    GA is deliberately excluded; see the test below.
    """
    assert _median_best(opt) <= _median_best("random"), \
        f"{opt} did not beat uniform sampling"


def test_ga_does_not_beat_uniform_sampling_at_a_small_budget():
    """A regression test for the paper's most surprising result.

    On the benchmark GA finishes behind uniform sampling at 150 evaluations on
    five of six networks. That is reproduced here on a six-dimensional sphere,
    with no simulator involved at all, which rules out any explanation that
    depends on SWMM or on the LID formulation: at this budget a population of
    nine has completed about six generations, and selection has barely had time
    to act. If this test ever starts failing, either the GA implementation
    changed or the budget did -- check which before treating it as a fix.
    """
    assert _median_best("ga") > _median_best("random")


def test_history_is_monotone():
    res = run(FakeProblem(D=6), "dycors", n_evals=30, seed=0, n_initial=10)
    h = res.history
    assert np.all(np.diff(h) <= 1e-12)
    assert h[-1] == pytest.approx(res.best_f)
    assert res.best_x.shape == (6,)


def test_initial_design_is_shared_and_inside_the_box():
    prob = FakeProblem(D=6)
    a = initial_design(prob, 24, seed=0)
    b = initial_design(prob, 24, seed=0)
    np.testing.assert_allclose(a, b)
    assert a.shape == (24, 6)
    assert a.min() >= 0 and a.max() <= 1
    unbiased = initial_design(prob, 24, seed=0, bias="uniform")
    assert unbiased.shape == a.shape
    with pytest.raises(ValueError, match="bias must be"):
        initial_design(prob, 24, seed=0, bias="nonsense")


def test_budget_below_the_initial_design_is_refused():
    with pytest.raises(ValueError, match="below the initial design"):
        run(FakeProblem(D=6), "random", n_evals=5, seed=0, n_initial=10)


def test_unknown_optimiser_lists_the_known_ones():
    with pytest.raises(KeyError, match="unknown optimiser"):
        run(FakeProblem(D=6), "gradient_descent", n_evals=30, n_initial=10)


def test_a_user_optimiser_can_be_registered():
    def greedy_centre(prob, n_evals, rng, X0, F0, **kw):
        X, F = list(X0), list(F0)
        while len(F) < n_evals:
            x = np.full(prob.D, 0.3)
            X.append(x)
            F.append(prob(x))
        return np.array(X), np.array(F), {"note": "always the optimum"}

    register("greedy_centre", greedy_centre)
    assert "greedy_centre" in lb.list_optimisers()
    res = run(FakeProblem(D=6), "greedy_centre", n_evals=30, seed=0, n_initial=10)
    assert res.best_f == pytest.approx(0.0, abs=1e-12)
    assert res.meta["note"] == "always the optimum"


def test_cmaes_asks_for_its_dependency_clearly():
    pytest.importorskip  # noqa: B018
    try:
        import cma  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="cma package"):
            run(FakeProblem(D=6), "cmaes", n_evals=30, seed=0, n_initial=10)


def test_bi_objective_front_is_nondominated():
    from lidbench.multiobjective import nondominated
    F = np.array([[0.1, 0.9], [0.5, 0.5], [0.9, 0.1], [0.6, 0.6]])
    mask = nondominated(F)
    assert mask.tolist() == [True, True, True, False]
