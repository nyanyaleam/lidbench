# The scoring protocol

Nine quantities. For each: what it measures, what a high value implies, what a
low value implies, and what it cannot say.

## Objective value *J*

What every single-objective run minimises. Dimensionless: flood volume divided
by the no-LID flood volume of the same network, plus a cost term normalised by
the cost of full conversion.

- `J = 1.0` — no better than doing nothing.
- `J = 0` — flooding eliminated at zero cost. Unattainable.
- **Lower is better.**

Comparable *between algorithms on one network*, not between networks: the
normalisation is per network. Network-level comparisons use ranks instead.

## Gap to the best known design (%)

`100 × (J − J*) / J*`, where `J*` is the best objective any method reached on
that network across the whole experiment.

- `0.0%` — matched the best design the experiment produced.
- `15%` — left roughly fifteen per cent more normalised flooding and cost on
  the table.
- **Negative** — a new reference. LIDBench does not clip it; report it.

**It is relative, not absolute.** It says how close a method came *within this
budget*, not how close to the true global optimum, which is unknown. A gap
below the network's noise floor means "indistinguishable from the best design",
not "slightly worse".

Medians are reported rather than means because the distribution across seeds is
skewed: one unlucky restart moves a mean and not a median.

## Tie rate

Fraction of a method's runs whose gap falls inside the network's noise floor.

- `1.00` — every seed reached a design the instrument cannot distinguish from
  the best. **Reliable**, not merely good on average.
- `0.45` — a coin flip. Running the optimiser a second time can return
  materially different advice.
- `0.00` — no seed ever got there.

Tie rate and median gap can disagree, and the disagreement is the interesting
case: a low median gap with a low tie rate is a method that usually gets close
but rarely arrives.

## Numerical noise floor (%)

A property of the network and the simulator, not of any algorithm, and the
resolution limit of the whole experiment. See
[`benchmark.md`](benchmark.md#the-numerical-noise-floor).

- **High** (Epsilon, 3.16%) — the scoring instrument is coarse; small
  differences cannot be attributed to the search.
- **Low** (Astlingen, 0.94%) — fine distinctions are meaningful.

Reporting an improvement smaller than the floor is reporting solver noise, and
no amount of statistical testing detects it: the test is applied to numbers the
simulator cannot resolve.

## Mann-Whitney *U*, exact, with Holm correction

Asks whether one sample's values tend to sit below the other's, assuming
nothing about their distribution.

**Use the exact test.** At complete separation with ten seeds a side the exact
test returns *p* = 1.08 × 10⁻⁵ where the normal approximation returns
1.83 × 10⁻⁴ — about seventeen times more conservative. SciPy's default switches
to the approximation silently above eight observations per group;
`mannwhitney_detail` reports which was used.

Because 21 pairs are tested per network, raw *p*-values are adjusted by Holm's
step-down procedure, which controls the probability of making even one false
claim across the family. The family is **per network**, not across networks.

- `p_holm < 0.05` — significant.
- `p_holm ≥ 0.05` — **inconclusive, never evidence of equivalence.** At ten
  seeds the test has no power to establish equivalence.

A small *p* says nothing about how large the difference is. That is the effect
size's job.

## Vargha-Delaney *A*₁₂

The probability that a random run of A beats a random run of B, ties counted as
half.

| value | meaning |
|---|---|
| 0.50 | interchangeable |
| 0.56 / 0.64 / 0.71 | small / medium / large (conventional thresholds) |
| 1.00 | complete separation: every run of A better than every run of B |
| < 0.50 | B is the better method |

Independent of sample size, so it answers the question a practitioner actually
asks: *if I run each method once, which is more likely to give me the better
design?*

## Mean rank and the Nemenyi critical distance

Where the pairwise tests compare methods *within* one network, the mean rank
compares them *across* the benchmark. Each method is ranked 1 to 7 on every
network and the ranks averaged.

- `1.0` — best on every network without exception.
- `7.0` — worst everywhere.

The Nemenyi critical distance is the rank separation two methods must exceed
before the dataset-level comparison is itself significant. At six networks and
seven methods it is **3.68 rank positions** — deliberately conservative, so
methods closer than that are not separated *by this test* even when the
per-network tests separate them decisively on ten seeds each.

The two analyses answer different questions and the per-network tests are the
more sensitive. Do not read a non-significant Nemenyi result as contradicting a
significant per-network one.

## Hypervolume

The bi-objective counterpart to the gap: the area of objective space dominated
by an approximated Pareto front, relative to a fixed reference point — here
`(1, 1)`, the no-LID design at zero cost.

- **Higher is better.** It rewards fronts that are both closer to the origin
  and wider in their spread of trade-offs.

One algorithm can have the higher hypervolume while still being dominated in a
particular region of the trade-off, which is why the fronts themselves should
be plotted beside the summary number.

## Calibration ratio

For the heteroscedastic surrogate: observed residual spread divided by
predicted residual spread.

- `1.0` — the stated uncertainty is exactly right.
- `> 1.0` — **over-confident** by that factor; widen the bands before reading
  them as reliability statements.
- `< 1.0` — over-cautious.

## Seconds per evaluation

The wall-clock cost of one SWMM run, which fixes what any budget costs. A high
value does not mean a network is hydraulically harder; it means the routing is
finer or the model larger. It is what makes evaluation efficiency a practical
rather than an academic argument.
