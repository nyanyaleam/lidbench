# Contributing

## What is most useful

1. **More networks.** Six is a first version, not a sample. A network from
   outside Europe and North America would be the single most valuable addition.
   See [`docs/adding-a-network.md`](docs/adding-a-network.md). **A network whose
   numerical noise floor is not reported will not be merged** — without it,
   nothing measured on that network can be interpreted.
2. **More optimisers.** Register yours, run it at the paper's budget and seed
   count, and open a pull request with the reference numbers and the code that
   produced them.
3. **Reproduction reports.** If you ran the benchmark and got different
   numbers, that is a bug report. Include your platform, your SWMM version and
   `lidbench info`.

## Ground rules for a new optimiser

- It must spend exactly `n_evals` calls of `prob(x)`, **including the initial
  design**. `tests/test_optimisers.py` checks this. Hidden evaluations make a
  method incomparable.
- It must use the `rng` it is given, never a global seed.
- Published defaults, not tuning. If you tuned it, say so in the pull request
  and state whether you tuned the baselines by the same procedure.

## Development

```bash
git clone https://github.com/OWNER/lidbench.git
cd lidbench
pip install -e ".[all]"
pytest -q                    # the SWMM-backed tests skip without pyswmm
ruff check src tests
```

The test suite runs in about 90 seconds without SWMM and about 100 seconds with
it. CI runs on Linux, macOS and Windows against Python 3.9, 3.11 and 3.13.

## Things that are deliberate, so please do not "fix" them

- **`tests/test_optimisers.py::test_ga_does_not_beat_uniform_sampling_at_a_small_budget`**
  asserts that GA finishes *behind* uniform sampling. That is the paper's most
  surprising result, reproduced on an analytic sphere with no simulator
  involved. If it starts failing, something changed in the GA or the budget.
- **Continuity errors above 2% on some Lancaster, Astlingen and Beta designs**
  are documented in `PROVENANCE.md` rather than fixed. An optimisation
  benchmark needs a stable objective, which these models have; it does not need
  a defensible water balance, which some of them do not.
- **Zone assignments ship as `zones.csv` and are not recomputed at import**, so
  a change in scikit-learn cannot silently change the benchmark.
- **The priority index warns below five zones.** It is degenerate there, and
  the warning is the honest behaviour.

## Reporting a bug

Include: `lidbench info`, your Python and pyswmm versions, the platform, and
the smallest script that reproduces it. If it concerns a numerical result,
include the seed.

## Licence of contributions

LIDBench is GPL-3.0-or-later. By opening a pull request you agree that your
contribution is released under those terms. If you add a network model, say in
the pull request where it came from and under what licence; a model that cannot
be redistributed under GPL-3.0 cannot be merged, though a script that fetches it
can be.
