# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The scoring protocol.

Nine quantities, and what each one means. The definitions here are the ones the
paper uses, and the module is deliberately independent of the rest of the
package so that it can score results produced by any code.

``gap_pct``
    Distance to the best design anyone has found for that network, as a
    percentage. ``0`` means the run matched it. Relative, not absolute: it says
    how close a method came within a budget, not how close to the true global
    optimum, which is unknown.
``tie_rate``
    Fraction of a method's runs whose gap falls inside the network's numerical
    noise floor, that is, the fraction indistinguishable from the best design
    found. Reliability rather than average quality, which is what matters when
    a planner runs the optimiser once.
``mannwhitney_exact``
    Exact two-sided Mann-Whitney U. At complete separation the exact test is
    far less conservative than the normal approximation: with ten seeds a side
    it returns p = 1.08e-5 where the asymptotic form returns 1.83e-4.
``holm``
    Holm step-down correction over the 21 pairs tested per network. A
    comparison that does not survive is inconclusive, never evidence of
    equivalence: at ten seeds the test cannot establish equivalence.
``a12``
    Vargha-Delaney A12: the probability that a random run of A beats a random
    run of B, ties counted as half. 0.50 is interchangeable; 0.56, 0.64 and
    0.71 are the small, medium and large thresholds; 1.00 is complete
    separation. Independent of sample size.
``mean_rank`` and ``nemenyi_cd``
    Dataset-level comparison across networks. The critical distance is wide at
    six networks (3.68 rank positions for seven methods), so methods closer
    than that are not separated *by that test* even when the per-network tests
    separate them decisively.
``hypervolume``
    The bi-objective counterpart to the gap: area of objective space dominated
    by a front, relative to a fixed reference point. Higher is better.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

#: Studentized range statistic over sqrt(2) for the Nemenyi test, by the number
#: of methods compared. Indexed from k = 2.
_NEMENYI_Q = {
    0.05: {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
           9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354,
           15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517, 20: 3.544},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693, 8: 2.780,
           9: 2.855, 10: 2.920, 11: 2.978, 12: 3.030, 13: 3.077, 14: 3.120,
           15: 3.159, 16: 3.196, 17: 3.230, 18: 3.261, 19: 3.291, 20: 3.319},
}


def gap_pct(f: float | Sequence[float], network,
            f_best: Optional[float] = None) -> np.ndarray | float:
    """Percentage gap to the best known objective for a network.

    Parameters
    ----------
    f
        One objective value or a sequence of them.
    network
        A :class:`~lidbench.networks.Network`, or a float giving ``f_best``
        directly.
    f_best
        Override the reference. Defaults to the best value in the packaged
        reference results for that network.
    """
    if f_best is None:
        if isinstance(network, (int, float)):
            f_best = float(network)
        else:
            from .reference import best_known
            f_best = best_known(network.name if hasattr(network, "name") else network)
    f_best = float(f_best)
    if f_best <= 0:
        raise ValueError("reference objective must be positive")
    g = (np.asarray(f, dtype=float) - f_best) / f_best * 100.0
    return float(g) if np.ndim(g) == 0 else g


def tie_rate(gaps: Sequence[float], noise_pct: float) -> float:
    """Fraction of runs falling inside the numerical noise floor."""
    g = np.asarray(gaps, dtype=float)
    if g.size == 0:
        return float("nan")
    return float(np.mean(g <= float(noise_pct)))


def a12(a: Sequence[float], b: Sequence[float], *, lower_is_better: bool = True) -> float:
    """Vargha-Delaney A12 for ``a`` against ``b``.

    With ``lower_is_better`` (the default for a minimisation objective), the
    returned value is the probability that a randomly chosen run of ``a``
    produces a *better*, that is lower, value than a randomly chosen run of
    ``b``, counting ties as half.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    diff = a[:, None] - b[None, :]
    wins = (diff < 0).sum() if lower_is_better else (diff > 0).sum()
    ties = (diff == 0).sum()
    return float((wins + 0.5 * ties) / (a.size * b.size))


def mannwhitney_exact(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Mann-Whitney U p-value, exact where scipy allows it.

    Falls back to the asymptotic form with a continuity correction when the
    samples are too large for the exact computation or hold ties, and reports
    which was used through the returned value alone -- use
    :func:`mannwhitney_detail` when the distinction matters.
    """
    return mannwhitney_detail(a, b)["p"]


def mannwhitney_detail(a: Sequence[float], b: Sequence[float]) -> Dict[str, object]:
    """As :func:`mannwhitney_exact`, returning the method actually used."""
    from scipy.stats import mannwhitneyu
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return {"p": float("nan"), "U": float("nan"), "method": "none"}
    try:
        r = mannwhitneyu(a, b, alternative="two-sided", method="exact")
        method = "exact"
    except ValueError:
        r = mannwhitneyu(a, b, alternative="two-sided", method="asymptotic",
                         use_continuity=True)
        method = "asymptotic"
    return {"p": float(r.pvalue), "U": float(r.statistic), "method": method}


def holm(pvals: Mapping[str, float] | Sequence[float],
         alpha: float = 0.05) -> Dict[str, float] | np.ndarray:
    """Holm step-down correction.

    Controls the probability of making even one false claim across a family of
    comparisons. Returns adjusted p-values in the same container type as the
    input; compare them with ``alpha`` directly.
    """
    if isinstance(pvals, Mapping):
        keys = list(pvals)
        adj = holm([pvals[k] for k in keys], alpha)
        return dict(zip(keys, adj))
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def pairwise_tests(samples: Mapping[str, Sequence[float]], *,
                   alpha: float = 0.05) -> pd.DataFrame:
    """Every pairwise comparison within one network.

    Returns one row per unordered pair with the raw and Holm-adjusted p-value,
    the A12 effect size, and a ``significant`` flag. The family over which Holm
    is applied is all pairs in ``samples``, which is how the paper applies it:
    per network, not across networks.
    """
    names = list(samples)
    rows: List[dict] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            det = mannwhitney_detail(samples[a], samples[b])
            rows.append(dict(a=a, b=b, p_raw=det["p"], U=det["U"],
                             test=det["method"],
                             a12=a12(samples[a], samples[b]),
                             n_a=len(samples[a]), n_b=len(samples[b])))
    if not rows:
        return pd.DataFrame(columns=["a", "b", "p_raw", "p_holm", "a12", "significant"])
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p_raw"].to_numpy())
    df["significant"] = df["p_holm"] < alpha
    df["better"] = np.where(df["a12"] > 0.5, df["a"], df["b"])
    return df


def mean_rank(table: pd.DataFrame) -> pd.Series:
    """Mean rank of each method across networks.

    ``table`` holds one row per network and one column per method, containing
    the statistic to be ranked (median gap, say). Lower values rank better, so
    a mean rank of 1.0 means best on every network without exception.
    """
    ranks = table.rank(axis=1, method="average")
    return ranks.mean(axis=0).sort_values()


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical distance for ``k`` methods over ``n`` datasets.

    Two methods whose mean ranks differ by less than this are not separated by
    the dataset-level test. The distance is deliberately conservative: at six
    networks and seven methods it is 3.68 rank positions, so the per-network
    tests on ten seeds each are substantially more sensitive.
    """
    if alpha not in _NEMENYI_Q:
        raise ValueError(f"alpha must be one of {sorted(_NEMENYI_Q)}")
    q = _NEMENYI_Q[alpha].get(int(k))
    if q is None:
        raise ValueError(f"no tabulated q for k={k} (supported: 2-20)")
    if n < 1:
        raise ValueError("n must be at least 1")
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def hypervolume(front: np.ndarray, reference: Sequence[float] = (1.0, 1.0)) -> float:
    """Hypervolume dominated by a two-objective front, for minimisation.

    Points not dominating the reference are ignored. ``front`` is ``(n, 2)``.
    """
    pts = np.atleast_2d(np.asarray(front, dtype=float))
    if pts.shape[1] != 2:
        raise ValueError("hypervolume here handles two objectives only")
    ref = np.asarray(reference, dtype=float)
    pts = pts[np.all(pts < ref, axis=1)]
    if pts.size == 0:
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    keep, best_y = [], np.inf
    for p in pts:
        if p[1] < best_y:
            keep.append(p)
            best_y = p[1]
    keep = np.array(keep)
    hv, prev_x = 0.0, ref[0]
    for p in keep[::-1]:
        hv += (prev_x - p[0]) * (ref[1] - p[1])
        prev_x = p[0]
    return float(hv)


def score_runs(results: Iterable, *, alpha: float = 0.05) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score a collection of :class:`~lidbench.problem.Result` objects.

    Groups by network and optimiser, computes median gap and tie rate against
    each network's own noise floor and best known objective, and runs the
    per-network pairwise tests.

    Returns
    -------
    summary : DataFrame
        One row per (network, optimiser).
    tests : DataFrame
        One row per pair per network, as :func:`pairwise_tests` returns.
    """
    from .networks import load_network
    from .optimisers import DISPLAY_NAME

    rows: List[dict] = []
    by_net: Dict[str, Dict[str, List[float]]] = {}
    for r in results:
        by_net.setdefault(r.network, {}).setdefault(r.optimiser, []).append(r.best_f)

    tests: List[pd.DataFrame] = []
    for net_name, per_opt in by_net.items():
        net = load_network(net_name)
        from .reference import best_known
        observed = min(min(v) for v in per_opt.values())
        f_ref = min(observed, best_known(net_name, default=observed))
        for opt, vals in per_opt.items():
            gaps = gap_pct(vals, net, f_best=f_ref)
            rows.append(dict(
                network=net.label, optimiser=DISPLAY_NAME.get(opt, opt),
                n_seeds=len(vals), median_gap_pct=float(np.median(gaps)),
                mean_gap_pct=float(np.mean(gaps)), best_f=float(np.min(vals)),
                tie_rate=tie_rate(gaps, net.noise_pct), noise_pct=net.noise_pct,
            ))
        if len(per_opt) > 1:
            t = pairwise_tests(per_opt, alpha=alpha)
            t.insert(0, "network", net.label)
            tests.append(t)

    summary = pd.DataFrame(rows).sort_values(["network", "median_gap_pct"])
    all_tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    return summary.reset_index(drop=True), all_tests
