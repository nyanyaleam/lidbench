# LIDBench

**A reproducible benchmark and surrogate-assisted optimisation toolkit for low
impact development (LID) allocation in EPA SWMM.**

[![tests](https://github.com/OWNER/lidbench/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/lidbench/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![licence: GPL-3.0](https://img.shields.io/badge/licence-GPL--3.0-blue.svg)](LICENSE)

Deciding how much green roof, permeable pavement and bioretention to build, and
where, is a simulation-based optimisation problem: each candidate design costs
a SWMM run. Published studies answer it with their own network, their own
storm, their own objective and their own budget, so two results cannot be
placed side by side even though both came out of the same simulator. LIDBench
fixes those choices and ships the baselines, so that the only thing varying
between two studies is the thing under test.

**What you get**

- **Six prepared networks** spanning two orders of magnitude in size and a
  factor of 250 in evaluation cost, with fixed zoning, buildable-area
  constraints, a cost model, a design storm and per-network simulation windows.
- **A measured numerical noise floor for every network** — how much the
  objective moves when only the routing time step changes, with the design held
  fixed. This is the resolution limit of the whole experiment, and we are not
  aware of a comparable figure being reported elsewhere in this literature.
- **Seven single-objective and two bi-objective optimisers** behind one
  interface, at published defaults, with no per-network tuning.
- **Reference results**, so a new method can be scored against the same
  reference designs without re-running the baselines.
- **A scoring protocol**: gap to the best known design, tie rate against the
  noise floor, exact Mann-Whitney U with Holm correction, Vargha-Delaney A12,
  mean rank and the Nemenyi critical distance.

## Install

```bash
pip install lidbench            # scoring, zoning, storms, reference tables
pip install "lidbench[swmm]"    # + pyswmm, needed to evaluate a design
pip install "lidbench[all]"     # + cma, matplotlib and the test tools
```

From a clone, for development:

```bash
git clone https://github.com/OWNER/lidbench.git
cd lidbench
pip install -e ".[all]"
pytest -q
```

Python 3.9 or newer. The benchmark data ships inside the package, so there is
nothing to download; point `LIDBENCH_DATA` at a directory to override it.

## Sixty-second start

```python
import lidbench as lb

lb.network_summary()        # the benchmark table

prob = lb.Problem("gamma")  # 19 subcatchments, 8 zones, D = 24
res  = lb.run(prob, "dycors", n_evals=150, seed=0)

print(res.best_f)                               # best objective reached
print(lb.gap_pct(res.best_f, prob.network))     # ... as a % gap to the reference
```

Or from the shell:

```bash
lidbench info                        # the benchmark table
lidbench info --network gamma        # one network in detail
lidbench run gamma dycors --seeds 3 --evals 150 -o runs.csv
lidbench score runs.csv              # gaps, tie rates, pairwise tests
```

## The benchmark

| network | subcatchments | area (ha) | imperv. % | zones | *D* | s/eval | noise floor % | window (h) |
|---|---|---|---|---|---|---|---|---|
| Theta | 2 | 200.0 | 25.0 | 2 | 6 | 0.069 | 1.09 | 12 |
| Astlingen | 10 | 180.2 | 100.0 | 5 | 15 | 0.084 | 0.94 | 12 |
| Lancaster | 29 | 66.9 | 47.8 | 8 | 24 | 0.192 | 1.43 | 12 |
| Gamma | 19 | 83.3 | 61.4 | 8 | 24 | 0.233 | 2.96 | 24 |
| Epsilon | 21 | 6729.0 | 41.0 | 8 | 24 | 0.580 | 3.16 | 12 |
| Beta | 165 | 131.5 | 47.8 | 8 | 24 | 18.453 | 1.79 | 24 |

`s/eval` is one SWMM evaluation on the reference machine, and it is what fixes
what any budget costs: 150 evaluations is 10 s on Theta and 46 min on Beta.
See [`docs/benchmark.md`](docs/benchmark.md) for how each quantity was measured
and [`src/lidbench/data/networks/PROVENANCE.md`](src/lidbench/data/networks/PROVENANCE.md)
for where the models came from and exactly what was changed in them.

### The decision problem

A design is a vector **x** ∈ [0,1]^*D* of coverage fractions, one per (zone, LID
type) pair, so *D* = 3 × *n*zones. Coverage 1.0 means every buildable square
metre of that type in that zone is converted. Buildable area is capped at 45%
of impervious area for green roof, 16.5% for permeable pavement and 1.28% for
bioretention, so **a design can never exceed physical availability** and no
penalty term or repair operator is needed — every algorithm searches the same
box-constrained space.

The objective is

```
J(x) = V_flood(x) / V_flood(0)  +  λ · C(x) / C_max       λ = 0.30
```

Both terms are dimensionless and bounded near [0,1], so objective values are
comparable across networks that differ by two orders of magnitude in absolute
flood volume. `J = 1` means no better than doing nothing. The bi-objective form
drops λ entirely.

### Read the noise floor before you read a result

Re-evaluating an *identical* design in SWMM does not return an identical
objective: the routing time step alone moves it by 0.94% to 3.16% depending on
the network. That is the benchmark's resolution limit.

> On Epsilon, a reported improvement of 3% is inside the model's own numerical
> resolution and carries no information. On Astlingen the same 3% is three
> times the floor and is real.

LIDBench uses the floor as an explicit tie criterion, which is what `tie_rate`
reports. Two designs differing by less than their network's floor are
indistinguishable, not "slightly different".

## Scoring a new optimiser

Register it, run it, place it beside the published baselines:

```python
import numpy as np, lidbench as lb
from lidbench.optimisers import register

def my_search(prob, n_evals, rng, X0, F0, **kw):
    X, F = list(X0), list(F0)
    while len(F) < n_evals:
        x = rng.random(prob.D)          # ... your method here
        X.append(x); F.append(prob(x))
    return np.array(X), np.array(F), {}

register("my_search", my_search)

runs = [lb.run("gamma", "my_search", n_evals=150, seed=s) for s in range(10)]
print(lb.score_against_reference(runs))
```

The contract is three lines long: spend exactly `n_evals` calls of `prob(x)`
including the initial design, keep designs inside [0,1]^*D*, and return
`(X, F, meta)`. See
[`examples/02_add_your_own_optimiser.py`](examples/02_add_your_own_optimiser.py).

## Adding your own network

The benchmark is meant to be extended. A network needs a SWMM `.inp`, a
decision-space table and a spec; `docs/adding-a-network.md` walks through it,
and `scripts/build_benchmark_data.py` is the script that built the six shipped
here, kept in the repository so the derivation is auditable.

**Measure your network's noise floor before you trust any result from it.** It
costs a handful of simulations and it tells you which differences are worth
interpreting.

## Reproducing the paper

```bash
python examples/04_reproduce_paper_results.py --networks all --seeds 10 --evals 150
```

That is roughly 50 CPU-hours, dominated by Beta. `--networks cheap` drops Beta
and Epsilon and finishes in about 20 minutes. The published numbers are in
`src/lidbench/data/reference/` and `lidbench reference` prints them.

## What this is not

- **Not a prediction tool.** Every network is uncalibrated and every storm is
  generic rather than drawn from local IDF curves. Nothing here supports a
  claim about a real catchment.
- **Not a SWMM emulator.** Every objective value comes from a SWMM run. The
  surrogates decide which design to simulate next; they never stand in for the
  simulator.
- **Not a complete account of what NBS are for.** The objective is one
  flood-volume term and one cost term. Reviews of this literature catalogue
  dozens of objectives and hundreds of assessment criteria; LIDBench asks
  whether a search procedure finds the optimum of a *stated* objective, not
  whether that objective is the one a city should adopt.

## Documentation

| page | what it covers |
|---|---|
| [`docs/benchmark.md`](docs/benchmark.md) | the six networks and how each quantity was measured |
| [`docs/scoring.md`](docs/scoring.md) | every reported quantity, and what high and low values imply |
| [`docs/optimisers.md`](docs/optimisers.md) | how each algorithm works, iteration by iteration |
| [`docs/adding-a-network.md`](docs/adding-a-network.md) | extending the benchmark |
| [`docs/api.md`](docs/api.md) | the public API |
| [`tutorials/`](tutorials/) | notebooks: getting started, scoring a method, rainfall uncertainty |

## Citing

If you use LIDBench, please cite both the software and the paper; see
[`CITATION.cff`](CITATION.cff).

## Licence and provenance

LIDBench is released under the **GNU General Public License v3.0 or later**.

The licence is copyleft because the benchmark data requires it. Five of the six
network models are derived from [pystorms](https://github.com/kLabUM/pystorms),
which is GPL-3.0, so redistributing them obliges us to pass those terms on. We
ship the models rather than a script that regenerates them, because an archived
artefact underpinning published results should be self-contained: a clone of
this repository runs without fetching anything, and cannot drift as its sources
change.

The sixth model derives from an EPA SWMM distribution example and is in the US
public domain. Full attribution is in [`NOTICE`](NOTICE), and what was changed
in each model is in
[`src/lidbench/data/networks/PROVENANCE.md`](src/lidbench/data/networks/PROVENANCE.md).

If you build on LIDBench, please cite both pystorms and this work.

## Acknowledgements

The networks come from the pystorms benchmark collection (kLabUM) and the EPA
SWMM distribution examples; Astlingen originates with the Astlingen benchmark
for integrated urban drainage control. The LID layouts, storms, zoning, cost
model, noise floors and all results are additions of this work, not part of any
source model.
