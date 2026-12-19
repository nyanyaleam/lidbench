# The optimisers

Seven single-objective algorithms behind one interface. Each receives the same
objective, dimensionality, evaluation budget, random stream and initial design,
and returns when the budget is exhausted.

All settings are **published defaults, not per-network tuning.** Tuning one
algorithm and not the others is the most common way a benchmark comparison is
biased, and tuning all of them would consume a budget far larger than the
comparison itself. The consequence is that these results describe out-of-the-box
behaviour, which is how these methods are used in applied studies.

| name | family | key setting |
|---|---|---|
| `random` | uniform sampling | — |
| `ga` | evolutionary | population min(20, 4 + ⌊3 ln *D*⌋), SBX + polynomial mutation |
| `pso` | population | same population, inertia 0.729, *c*₁ = *c*₂ = 1.494 |
| `cmaes` | population | same population, σ₀ = 0.25 (needs `cma`) |
| `bogp` | surrogate | Matérn-5/2 GP with ARD, expected improvement |
| `turbo` | surrogate | one trust region, standard success/failure tolerances |
| `dycors` | surrogate | cubic RBF, perturbation probability min(20/*D*, 1), decaying |

## Uniform sampling is the floor, not a competitor

`random` draws designs independently and uniformly from the box. It is the
reference against which any search must justify itself: **an optimiser that
cannot beat uniform sampling at a given budget is not performing optimisation
at that budget.** On this benchmark, GA does not clear it on five of six
networks at 150 evaluations.

## The surrogate-assisted methods, iteration by iteration

These are the ones that carry the result, so their operation is worth stating
concretely.

### DYCORS

Maintains a cubic radial basis function interpolant through every design
evaluated so far. Each iteration:

1. Generate a large pool of candidates by perturbing the current best design,
   changing only a randomly chosen subset of coordinates. The expected number
   perturbed starts near *D* and decays toward one as the budget is consumed,
   so the search becomes progressively more local **with no explicit switch
   between phases**.
2. Score each candidate on two criteria — predicted objective under the
   interpolant, and distance from the nearest design already evaluated —
   combined with a weight that itself cycles across iterations, alternating
   between exploiting the surface and filling unexplored regions.
3. Simulate the single best-scoring candidate. Refit. Contract the
   perturbation radius after a run of failures, expand it after a run of
   successes.

**One SWMM run per iteration, everything else on an algebraic surface.** That is
the direct source of its low cost per unit of improvement.

### BO-GP

The same one-evaluation-per-iteration rhythm, with a Gaussian process in place
of the interpolant — Matérn-5/2 kernel with automatic relevance determination —
and the next design chosen by maximising expected improvement over the box with
multi-start L-BFGS-B.

The GP supplies a predictive variance as well as a mean, so exploration lives
inside the acquisition function rather than in a separate distance term. **The
price is a fitting cost that grows with the cube of the number of
evaluations**, already noticeable by the end of a 150-evaluation run and
dominant in the 300-evaluation bi-objective runs.

### TuRBO

Targets the known weakness of a single global GP in higher dimensions — its
length scales are fitted to the entire box and therefore over-smooth local
structure — by confining the acquisition to a hyper-rectangular trust region
centred on the current best design, with side lengths scaled by the fitted
length scales.

The region shrinks after a run of unsuccessful proposals, grows after a run of
successful ones, and **restarts from a fresh sample once it falls below a size
threshold**, which stops the search committing permanently to one basin.

## Writing your own

Three rules:

1. Spend exactly `n_evals` calls of `prob(x)`, **including the initial
   design**. The test suite checks this; an optimiser that spends hidden
   evaluations is not comparable.
2. Keep every design inside [0,1]^*D*.
3. Return `(X, F, meta)` with `X` of shape `(n_evals, D)`.

```python
import numpy as np
from lidbench.optimisers import register

def my_search(prob, n_evals, rng, X0, F0, **kw):
    """prob(x) -> float; rng is a seeded numpy Generator; X0/F0 are the
    shared initial design and its objective values, already evaluated."""
    X, F = list(X0), list(F0)
    while len(F) < n_evals:
        x = np.clip(X[int(np.argmin(F))] + 0.1 * rng.normal(size=prob.D), 0, 1)
        X.append(x)
        F.append(prob(x))
    return np.array(X), np.array(F), {}

register("my_search", my_search)
```

Use `rng` for every random draw, never a global seed, or your runs will not
reproduce.

## The shared initial design

All algorithms start from the same 24 Latin hypercube points, biased toward
high-priority zones, so that **no algorithm is advantaged by a better starting
point**. The bias is an experimental control, not a contribution.

Whether it helps or hinders any particular algorithm is a separate question:
pass `bias="uniform"` for the unbiased control arm, and see
`examples/05_warm_start_ablation.py`. A smoke-budget preview suggested the
priority bias makes GA *worse*, which if it survives at full budget is a
confound worth reporting rather than hiding.

## Bi-objective

`nsga2` (non-dominated sorting with crowding distance) and `mobo` (ParEGO:
augmented Chebyshev scalarisation with a fresh weight vector each iteration,
solved with a GP). Both drop the cost weight λ entirely, which is how the
headline ranking is checked for dependence on that constant.

```python
from lidbench.multiobjective import run_multi
X, F, info = run_multi("gamma", "mobo", n_evals=300, seed=0)
print(info["hypervolume"], F[info["nondominated"]])
```
