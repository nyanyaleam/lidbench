# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The scoring protocol is the part other people will reuse, so it is pinned."""
import numpy as np
import pandas as pd
import pytest

from lidbench.scoring import (
    a12,
    gap_pct,
    holm,
    hypervolume,
    mannwhitney_detail,
    mean_rank,
    nemenyi_cd,
    pairwise_tests,
    tie_rate,
)


def test_gap_is_zero_at_the_reference():
    assert gap_pct(0.8, 0.8) == pytest.approx(0.0)
    assert gap_pct(0.88, 0.8) == pytest.approx(10.0)
    assert gap_pct(0.76, 0.8) == pytest.approx(-5.0)  # beating it is allowed


def test_tie_rate_uses_the_noise_floor():
    assert tie_rate([0.1, 0.5, 4.0], noise_pct=1.0) == pytest.approx(2 / 3)
    assert tie_rate([5.0, 6.0], noise_pct=1.0) == 0.0
    assert tie_rate([], noise_pct=1.0) != tie_rate([], noise_pct=1.0)  # nan


def test_a12_endpoints_and_direction():
    assert a12([1, 2, 3], [4, 5, 6]) == 1.0          # every a beats every b
    assert a12([4, 5, 6], [1, 2, 3]) == 0.0
    assert a12([1, 2, 3], [1, 2, 3]) == 0.5
    assert a12([1, 1], [1, 1]) == 0.5                # all ties


def test_exact_test_is_less_conservative_at_complete_separation():
    """The headline statistical point of the paper, as a regression test."""
    a = list(np.arange(10) * 0.001)
    b = list(1.0 + np.arange(10) * 0.001)
    exact = mannwhitney_detail(a, b)
    assert exact["method"] == "exact"
    assert exact["p"] == pytest.approx(1.0825e-5, rel=1e-2)
    from scipy.stats import mannwhitneyu
    asym = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic",
                        use_continuity=True).pvalue
    assert exact["p"] < asym / 10, "exact should be far smaller than asymptotic"


def test_holm_is_monotone_and_bounded():
    p = [0.001, 0.01, 0.04, 0.5]
    adj = holm(p)
    assert np.all(np.diff(adj) >= -1e-12), "adjusted p-values must not decrease"
    assert np.all(adj >= np.array(p) - 1e-12)
    assert np.all(adj <= 1.0)
    assert holm({"a": 0.01, "b": 0.5})["a"] == pytest.approx(0.02)


def test_holm_on_an_empty_family():
    assert len(holm([])) == 0


def test_nemenyi_matches_the_published_value():
    """Seven methods over six networks gives 3.68 rank positions."""
    assert nemenyi_cd(7, 6) == pytest.approx(3.68, abs=0.01)
    assert nemenyi_cd(7, 6, alpha=0.10) < nemenyi_cd(7, 6, alpha=0.05)
    assert nemenyi_cd(7, 24) < nemenyi_cd(7, 6)  # more datasets, tighter test
    with pytest.raises(ValueError):
        nemenyi_cd(99, 6)


def test_mean_rank_of_a_clear_winner():
    t = pd.DataFrame({"good": [1.0, 1.0, 1.0], "bad": [2.0, 2.0, 2.0]})
    mr = mean_rank(t)
    assert mr["good"] == 1.0 and mr["bad"] == 2.0
    assert list(mr.index)[0] == "good"


def test_hypervolume_of_a_single_point():
    assert hypervolume(np.array([[0.5, 0.5]]), (1.0, 1.0)) == pytest.approx(0.25)
    assert hypervolume(np.array([[1.5, 0.5]]), (1.0, 1.0)) == 0.0  # dominated by ref
    wide = hypervolume(np.array([[0.2, 0.8], [0.8, 0.2]]), (1.0, 1.0))
    narrow = hypervolume(np.array([[0.8, 0.8]]), (1.0, 1.0))
    assert wide > narrow


def test_pairwise_tests_shape_and_flags():
    samples = {"a": [0.1] * 5, "b": [0.2] * 5, "c": [0.3] * 5}
    df = pairwise_tests(samples)
    assert len(df) == 3                       # 3 choose 2
    assert {"p_raw", "p_holm", "a12", "significant", "better"} <= set(df.columns)
    assert (df["p_holm"] >= df["p_raw"] - 1e-12).all()
