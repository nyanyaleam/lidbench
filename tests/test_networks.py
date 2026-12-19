# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The benchmark must describe itself consistently."""
import numpy as np
import pytest

import lidbench as lb
from lidbench.networks import BUILDABLE_SHARE, LID_TYPES, areas_from_x, cost_of

EXPECTED_D = {"theta": 6, "zeta": 15, "gamma": 24, "epsilon": 24,
              "lancaster": 24, "beta": 24}


def test_six_networks():
    assert sorted(lb.list_networks()) == sorted(EXPECTED_D)


@pytest.mark.parametrize("name,D", sorted(EXPECTED_D.items()))
def test_dimension_matches_the_paper(name, D):
    net = lb.load_network(name)
    assert net.D == D == 3 * net.n_zones


@pytest.mark.parametrize("name", sorted(EXPECTED_D))
def test_spec_is_self_consistent(name):
    net = lb.load_network(name)
    assert len(net.design) == net.n_sub
    assert len(net.zones) == net.n_sub
    assert set(net.zones.tolist()) == set(range(net.n_zones))
    assert net.noise_pct > 0
    assert net.base_flood_m3 > 0
    assert net.s_per_eval > 0
    assert net.window_h in (12, 24)
    assert net.inp_path.exists()


@pytest.mark.parametrize("name", sorted(EXPECTED_D))
def test_buildable_shares_hold(name):
    """Buildable area is a fixed rescaling of impervious area."""
    net = lb.load_network(name)
    imp = float(net.design["imp_a"].sum())
    for t in LID_TYPES:
        share = float(net.design[t].sum()) / imp
        assert share == pytest.approx(BUILDABLE_SHARE[t], rel=0.02), t


def test_networks_are_ordered_by_evaluation_cost():
    costs = [lb.load_network(n).s_per_eval for n in lb.list_networks()]
    assert costs == sorted(costs)
    assert costs[-1] / costs[0] > 100, "the benchmark should span evaluation cost"


@pytest.mark.parametrize("name", sorted(EXPECTED_D))
def test_zero_and_one_bracket_the_decision_space(name):
    net = lb.load_network(name)
    zero = areas_from_x(net, np.zeros(net.D))
    full = areas_from_x(net, np.ones(net.D))
    for t in LID_TYPES:
        assert float(zero[t].sum()) == pytest.approx(0.0)
        assert float(full[t].sum()) == pytest.approx(float(net.design[t].sum()))
    assert cost_of(net, zero) == pytest.approx(0.0)
    assert cost_of(net, full) == pytest.approx(net.cost_max, rel=1e-9)


def test_decision_vector_is_validated():
    net = lb.load_network("theta")
    with pytest.raises(ValueError, match="expects D"):
        areas_from_x(net, np.zeros(net.D + 1))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        areas_from_x(net, np.full(net.D, 1.5))


def test_a_zone_scales_only_its_own_subcatchments():
    net = lb.load_network("gamma")
    x = np.zeros(net.D)
    x[0] = 1.0                      # zone 0, green roof only
    areas = areas_from_x(net, x)
    in_zone = net.zones == 0
    assert float(areas.loc[in_zone, "GR"].sum()) > 0
    assert float(areas.loc[~in_zone, "GR"].sum()) == pytest.approx(0.0)
    assert float(areas["PP"].sum()) == pytest.approx(0.0)


def test_unknown_network_names_itself_clearly():
    with pytest.raises(KeyError, match="unknown network"):
        lb.load_network("atlantis")
