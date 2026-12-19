# API reference

Everything in this table is importable from the top level, as
`lidbench.<name>`.

## Benchmark

| call | returns |
|---|---|
| `list_networks()` | network names, ordered by evaluation cost |
| `load_network(name)` | a `Network`; cached and immutable |
| `network_summary()` | the benchmark table as a DataFrame |
| `Network.D` | decision dimension, `3 * n_zones` |
| `Network.noise_pct` | numerical noise floor, % |
| `Network.base_flood_m3` | no-LID flood volume under the design storm |
| `Network.buildable_m2` | buildable area per LID type, m² |
| `Network.cost_max` | cost of converting every buildable m² |

## Problem

| call | returns |
|---|---|
| `Problem(network, lam=0.30, cache=True, keep_inp=False, work=None)` | the problem |
| `prob(x)` | the objective *J*, a float |
| `prob.evaluate(x)` | dict: `J`, `flood_m3`, `peak_flood_cms`, `cost`, `cost_frac`, `flood_frac`, `wall_s` |
| `prob.evaluate_multi(x)` | `[flood_frac, cost_frac]`, unweighted |
| `prob.set_storm(intensity)` | evaluate against another rainfall series; clears the cache |
| `prob.describe()` | the problem's constants, as JSON |

`evaluate` needs `pyswmm`. Everything else in the package does not.

## Optimisation

| call | returns |
|---|---|
| `list_optimisers()` | registered names |
| `run(prob, optimiser, n_evals=150, seed=0, n_initial=24, bias="priority")` | a `Result` |
| `optimisers.register(name, fn)` | adds an optimiser |
| `optimisers.initial_design(prob, n, seed, bias)` | the shared starting sample |
| `Result.best_f` / `.best_x` / `.history` | best objective, design, running best |
| `multiobjective.run_multi(prob, optimiser, n_evals=300)` | `(X, F, info)` |

## Scoring

| call | returns |
|---|---|
| `gap_pct(f, network, f_best=None)` | % gap to the reference |
| `tie_rate(gaps, noise_pct)` | fraction inside the noise floor |
| `a12(a, b)` | Vargha-Delaney effect size |
| `mannwhitney_exact(a, b)` | two-sided *p*, exact where possible |
| `scoring.mannwhitney_detail(a, b)` | `p`, `U` and which test was used |
| `holm(pvals, alpha=0.05)` | Holm-adjusted *p*-values |
| `scoring.pairwise_tests(samples)` | every pair, with `p_holm`, `a12`, `significant` |
| `mean_rank(table)` | mean rank per method across networks |
| `nemenyi_cd(k, n, alpha=0.05)` | critical distance |
| `scoring.hypervolume(front, reference)` | dominated area, two objectives |
| `score_runs(results)` | `(summary, tests)` DataFrames |

## Reference results

| call | returns |
|---|---|
| `reference_summary()` | published median gap, tie rate and *J* per (network, method) |
| `reference.best_known(network)` | the reference objective `J*` |
| `score_against_reference(results)` | your method placed beside the baselines |

## Storms and uncertainty

| call | returns |
|---|---|
| `design_storm()` | the 110 mm, 2 h Chicago hyetograph, mm/h |
| `chicago(depth_mm, duration_h, dt_min)` | any Chicago hyetograph |
| `ensemble()` | `(members, index)` for the 32-member Sobol ensemble |
| `uncertainty.MLHGP().fit(X, Y)` | heteroscedastic GP; `.calibration_` after fitting |
| `MLHGP.predict(X)` | `(mean, sd)` |
| `MLHGP.probability_below(X, target)` | reliability against a design target |

## Environment variables

| variable | effect |
|---|---|
| `LIDBENCH_DATA` | use a `data/` directory outside the installed package |
| `LIDBENCH_WORK` | where SWMM input and report files are written during runs |
