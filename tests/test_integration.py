# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""End-to-end checks that actually run SWMM.

Skipped automatically when pyswmm is not installed. Gamma is used because it is
cheap (about 0.23 s per evaluation) and because its documented figures give
something to check against.
"""
import numpy as np
import pytest

import lidbench as lb

pytestmark = pytest.mark.swmm


def test_no_lid_reproduces_the_packaged_baseline(tmp_path):
    """The strongest single check: a zero design must return Table 1's volume."""
    net = lb.load_network("gamma")
    prob = lb.Problem(net, work=tmp_path)
    r = prob.evaluate(np.zeros(prob.D))
    assert r["flood_m3"] == pytest.approx(net.base_flood_m3, rel=0.01)
    assert r["flood_frac"] == pytest.approx(1.0, rel=0.01)
    assert r["cost"] == pytest.approx(0.0)


def test_full_coverage_reproduces_the_published_reduction(tmp_path):
    net = lb.load_network("gamma")
    prob = lb.Problem(net, work=tmp_path)
    r = prob.evaluate(np.ones(prob.D))
    reduction_pct = (1 - r["flood_frac"]) * 100
    assert reduction_pct == pytest.approx(29.2, abs=1.0)
    assert r["cost_frac"] == pytest.approx(1.0, rel=1e-6)


def test_more_lid_floods_less(tmp_path):
    prob = lb.Problem("gamma", work=tmp_path)
    floods = [prob.evaluate(np.full(prob.D, c))["flood_m3"] for c in (0.0, 0.5, 1.0)]
    assert floods[0] > floods[1] > floods[2]


def test_the_cache_makes_a_repeat_free(tmp_path):
    prob = lb.Problem("gamma", work=tmp_path, cache=True)
    x = np.full(prob.D, 0.25)
    first = prob.evaluate(x)
    second = prob.evaluate(x)
    assert first["J"] == second["J"]
    assert prob.n_calls == 2


def test_a_short_run_completes_and_scores(tmp_path):
    prob = lb.Problem("gamma", work=tmp_path)
    res = lb.run(prob, "dycors", n_evals=30, seed=0, n_initial=10)
    assert res.n_evals == 30
    assert np.isfinite(res.best_f)
    summary, _ = lb.score_runs([res])
    assert len(summary) == 1
    assert summary.iloc[0]["network"] == "Gamma"
