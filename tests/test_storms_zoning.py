# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
import numpy as np
import pandas as pd
import pytest

from lidbench.priority import entropy_weights, minmax, priority_index
from lidbench.storms import DESIGN_DEPTH_MM, DESIGN_DT_MIN, chicago, design_storm
from lidbench.zoning import default_n_zones, kmeans_zones


def test_chicago_integrates_to_the_requested_depth():
    for depth in (20.0, 110.0, 160.0):
        i = chicago(depth)
        total = i.sum() * DESIGN_DT_MIN / 60.0
        assert total == pytest.approx(depth, rel=1e-9)


def test_design_storm_is_the_documented_one():
    i = design_storm()
    assert len(i) == 24                                     # 2 h at 5 min
    assert i.sum() * DESIGN_DT_MIN / 60 == pytest.approx(DESIGN_DEPTH_MM)
    assert int(np.argmax(i)) == pytest.approx(len(i) * 0.40, abs=1)


def test_zone_counts_follow_the_rule():
    assert default_n_zones("theta", 2) == 2
    assert default_n_zones("zeta", 10) == 5
    assert default_n_zones("gamma", 19) == 8
    assert default_n_zones("unknown_big", 50) == 8
    assert default_n_zones("unknown_small", 3) == 3


def test_kmeans_zoning_is_reproducible_and_labelled_stably():
    rng = np.random.default_rng(0)
    xy = rng.random((40, 2)) * 1000
    a = kmeans_zones(xy, 8, seed=0)
    b = kmeans_zones(xy, 8, seed=0)
    assert np.array_equal(a, b)
    assert set(a.tolist()) == set(range(8))
    scaled = kmeans_zones(xy * 1000, 8, seed=0)   # units must not matter
    assert np.array_equal(a, scaled)


def test_kmeans_rejects_bad_shapes():
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        kmeans_zones(np.zeros((5, 3)), 2)


def test_minmax_handles_a_constant_vector():
    assert np.all(minmax(np.full(4, 7.0)) == 0.0)
    assert minmax([0.0, 5.0, 10.0]).tolist() == [0.0, 0.5, 1.0]


def test_entropy_weights_favour_informative_criteria():
    m = np.column_stack([np.linspace(0, 1, 6), np.full(6, 0.5)])
    w = entropy_weights(m)
    assert w[0] > w[1], "the varying criterion should carry more weight"
    assert w.sum() == pytest.approx(1.0)


def test_priority_index_warns_when_zones_are_too_few():
    crit = pd.DataFrame({"flood_risk": [1.0, 2.0], "imperviousness": [0.3, 0.6]})
    with pytest.warns(UserWarning, match="degenerate"):
        out = priority_index(crit)
    assert "priority" in out.columns
    assert out["priority"].between(0, 1).all()
