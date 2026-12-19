#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Everything you can do without a SWMM install.

Zoning, buildable area, the design storm, the scoring protocol and the
published reference results all work from the packaged data alone. Only
*evaluating* a design needs pyswmm.

    python examples/03_explore_without_swmm.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import lidbench as lb
from lidbench.networks import areas_from_x, cost_of
from lidbench.scoring import nemenyi_cd, pairwise_tests


def main() -> None:
    pd.set_option("display.width", 120)

    print("=" * 70)
    print("THE BENCHMARK")
    print("=" * 70)
    print(lb.network_summary().to_string(index=False))

    print("\n" + "=" * 70)
    print("ONE NETWORK IN DETAIL")
    print("=" * 70)
    net = lb.load_network("gamma")
    print(net)
    print("  buildable area: " + ", ".join(
        f"{t} {v:,.0f} m2" for t, v in net.buildable_m2.items()))
    print(f"  cost of full conversion: {net.cost_max:,.0f}")
    print(f"  zones hold {np.bincount(net.zones)} subcatchments respectively")

    print("\n  a design that converts every green roof in zone 0 and nothing else:")
    x = np.zeros(net.D)
    x[0] = 1.0
    areas = areas_from_x(net, x)
    print(f"    green roof area  {areas['GR'].sum():,.0f} (model units)")
    print(f"    cost             {cost_of(net, areas):,.0f}"
          f"  = {cost_of(net, areas) / net.cost_max:.1%} of full conversion")

    print("\n" + "=" * 70)
    print("THE DESIGN STORM")
    print("=" * 70)
    i = lb.design_storm()
    print(f"  {len(i)} steps of 5 min, peak {i.max():.1f} mm/h at step "
          f"{int(np.argmax(i))}, total {i.sum() * 5 / 60:.1f} mm")

    print("\n" + "=" * 70)
    print("PUBLISHED REFERENCE RESULTS")
    print("=" * 70)
    ref = lb.reference_summary()
    pivot = ref.pivot(index="method", columns="network", values="median_gap_pct")
    print("  median gap to the best known design, %:")
    print(pivot.round(2).to_string())
    print("\n  mean rank across the six networks (1.0 = best everywhere):")
    print(lb.mean_rank(pivot.T).round(2).to_string())
    print(f"\n  Nemenyi critical distance, 7 methods over 6 networks: "
          f"{nemenyi_cd(7, 6):.2f} rank positions")
    print("  Methods closer together than that are not separated by that test.")

    print("\n" + "=" * 70)
    print("THE SCORING PROTOCOL ON SYNTHETIC SAMPLES")
    print("=" * 70)
    rng = np.random.default_rng(0)
    samples = {
        "good":   list(0.80 + 0.001 * rng.random(10)),
        "fair":   list(0.84 + 0.010 * rng.random(10)),
        "poor":   list(0.95 + 0.010 * rng.random(10)),
    }
    print(pairwise_tests(samples).round(5).to_string(index=False))
    print("\n  note 'test' = exact: at ten seeds a side the exact Mann-Whitney")
    print("  is about seventeen times less conservative than the normal")
    print("  approximation SciPy would otherwise use.")

    print("\n  gap and tie rate against Gamma's 2.96% noise floor:")
    for name, vals in samples.items():
        gaps = lb.gap_pct(vals, net)
        print(f"    {name:6s} median gap {np.median(gaps):6.2f}%   "
              f"tie rate {lb.tie_rate(gaps, net.noise_pct):.2f}")


if __name__ == "__main__":
    main()
