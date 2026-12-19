# The benchmark

Six SWMM networks, fixed so that two studies can be compared. This page says
what was fixed and how each quantity was measured. Where the models came from,
and exactly what was changed in them, is in
[`../src/lidbench/data/networks/PROVENANCE.md`](../src/lidbench/data/networks/PROVENANCE.md).

## What the six span

| property | range across the six |
|---|---|
| subcatchments | 2 to 165 |
| catchment area | 66.9 to 6729 ha |
| decision variables *D* | 6 to 24 |
| seconds per evaluation | 0.069 to 18.453 (a factor of 267) |
| numerical noise floor | 0.94% to 3.16% |
| max achievable flood reduction | 29.2% to 46.1% |

They do **not** span geography, climate region, or any sampling of real
drainage systems. Five derive from one public collection and one from a North
American sewershed.

## The design storm, and why 110 mm

Every candidate design is evaluated against one 2 h Chicago hyetograph at a
5 min step, with the peak at 40% of the duration.

The depth was not assumed. Sweeping depth from 20 to 160 mm and recording, per
network, the flood reduction achievable at maximum LID coverage gives three
regimes:

- **Below about 50 mm** several networks reach complete flood elimination. The
  objective saturates, so every sufficiently large design scores identically
  and no optimiser can be distinguished from another.
- **Above about 130 mm** achievable reduction falls below 20% everywhere and
  the allocation decision stops mattering.
- **110 mm** is the only depth at which all six sit inside the responsive band,
  giving maximum achievable reductions of 29.2% to 46.1%.

```python
from lidbench.storms import design_storm, chicago
i = design_storm()                 # 24 steps of mm/h, integrating to 110 mm
i50 = chicago(50.0)                # any other depth
```

## Simulation windows

Flood volume keeps accumulating while a network stays surcharged, so the window
is part of the objective definition, not a detail. Windows were chosen per
network by extending until total flood volume changed by less than 1%: 12 h for
Theta, Astlingen, Epsilon and Lancaster; 24 h for Gamma, which loses 14.5% of
its flood volume at 12 h.

Beta never converges — 72,157 m³ at 12 h rising to 80,032 m³ at 72 h — and is
fixed at 24 h by convention, capturing 91.9% of its 72 h volume. Beta's
flooding is not tidal: with zero rainfall it floods exactly 0 m³ at every
window.

## The numerical noise floor

**Re-evaluating an identical design in SWMM does not return an identical
objective.** Routing time step, continuity tolerance and the interaction
between them perturb the computed flood volume by an amount that has nothing to
do with the design. Measured by re-evaluating a fixed maximum-LID design at
three routing settings (300/30, 120/15 and 60/10 s):

| network | noise floor |
|---|---|
| Astlingen | 0.94% |
| Theta | 1.09% |
| Lancaster | 1.43% |
| Beta | 1.79% |
| Gamma | 2.96% |
| Epsilon | 3.16% |

Two consequences:

1. **A convergence target of 1%, common in this literature, is below the
   simulator's own resolution on four of the six networks.** Set any
   "evaluations to reach within *x*%" target at roughly twice the floor.
2. **The noise is deterministic, not random.** Repeated seeds will not average
   it away, and a significance test will still report it as significant. It has
   to be handled by a threshold, which is what `tie_rate` does.

```python
net = lb.load_network("epsilon")
net.noise_pct            # 3.16
lb.scoring.tie_rate(gaps, net.noise_pct)
```

## Zoning

Optimising a coverage fraction for every subcatchment separately would make
dimensionality a property of model discretisation rather than of the decision,
and would produce designs no utility could stage. Each network is partitioned
into spatially contiguous zones by k-means on subcatchment centroids: eight
zones for networks of 19 subcatchments or more, five for Astlingen, two for
Theta. **A zone is the unit at which a programme would be tendered and built.**

Where a model carries no subcatchment polygons, centroids fall back to the
coordinates of the subcatchment's outlet node. Zone labels are sorted by
distance from the origin of the standardised coordinates, so indices are stable
across platforms — they appear in published figures.

The assignment ships with the package as `zones.csv` per network; it is not
recomputed at import, so a change in scikit-learn cannot silently change the
benchmark.

## Buildable area

Each LID type can occupy only a fixed share of a subcatchment's impervious
area, reflecting what is physically convertible:

| type | share of impervious area | unit cost |
|---|---|---|
| green roof | 45% | 515 / m² |
| permeable pavement | 16.5% | 420 / m² |
| bioretention | 1.28% | 580 / m² |

Total 62.8%. These shares are a modelling assumption inherited with the source
models rather than a survey, so **buildable area is a fixed rescaling of
imperviousness** — and bioretention's small share is why the optimiser
exhausts the cheap, abundant options first in every optimised design.

Only *relative* costs matter, since cost enters the objective normalised by the
cost of full conversion.

## The allocation priority index

Five criteria per zone — flood risk, imperviousness, LID capacity, runoff
density and compactness — min-max normalised within the network and combined by
entropy weighting tempered by an AHP prior.

Its only role in the optimisation experiments is to bias the shared initial
design of experiments, so that no algorithm is advantaged by a better starting
point. It is an experimental control, not a contribution.

**It is degenerate where the zone count is small.** With two zones, min-max
normalisation returns a matrix of ones and zeros and the separation is an
artefact. `priority_index` warns below five zones. Read it as informative from
roughly eight zones upward.

## Verifying your install reproduces the benchmark

The sharpest check takes two SWMM runs:

```python
import numpy as np, lidbench as lb
prob = lb.Problem("gamma")
assert abs(prob.evaluate(np.zeros(prob.D))["flood_m3"]
           / prob.network.base_flood_m3 - 1) < 0.01          # baseline
full = prob.evaluate(np.ones(prob.D))
assert abs((1 - full["flood_frac"]) * 100 - 29.2) < 1.0       # max reduction
```

Both are in the test suite as `tests/test_integration.py`.
