# Adding your own network

The benchmark is meant to be extended. Six networks is a first version, not a
finished sample: they were chosen for availability and for spanning evaluation
cost, and they are not geographically representative.

## What a network needs

A directory under `data/networks/<name>/` with four files:

```
model.inp             the SWMM model, with its maximum LID layout applied
decision_space.csv    one row per subcatchment
zones.csv             the fixed zone assignment
spec.json             the measured quantities
```

### `decision_space.csv`

| column | meaning | units |
|---|---|---|
| `sub` | subcatchment name, **exactly as the .inp spells it** | — |
| `area` | subcatchment area | model's own (ft² or m²) |
| `imp_a` | impervious area | model's own |
| `GR`, `PP`, `BC` | maximum buildable area per LID type | model's own |
| `flen` | LID drainage path length | model's own length unit |

Numeric subcatchment names are the usual trap: SWMM names are strings, and
`102` read through pandas and written back as `102.0` makes SWMM fail with
`ERROR 209: undefined object`. `lidbench.swmmio.subcatchment_id` handles this;
use it rather than `str()`.

### `spec.json`

```json
{
  "name": "mytown", "label": "My Town", "us_units": true,
  "n_sub": 42, "n_zones": 8,
  "area_ha": 120.0, "imperv_pct": 52.0, "max_lid_pct": 32.7,
  "window_h": 12, "s_per_eval": 0.31,
  "noise_pct": 1.8, "base_flood_m3": 21500.0,
  "max_reduction_pct": 33.4
}
```

## The four measurements you must make first

Skipping any of these makes results from your network uninterpretable.

**1. The simulation window.** Flood volume accumulates while the network stays
surcharged, so the window is part of the objective. Extend it until total flood
volume changes by less than 1%. If it never converges, fix it by convention and
say so.

**2. The baseline flood volume.** One run at zero LID, in the chosen window,
under the design storm. It is the denominator of the flood term.

**3. The numerical noise floor.** Re-evaluate *one fixed design* at three
routing settings (300/30, 120/15, 60/10 s) and take the spread in the objective
as a percentage. **This costs three simulations and it is the single most
useful number you will measure**: it tells you in advance which differences in
your own results mean anything.

**4. Responsiveness at the design storm.** Flood reduction at maximum LID
coverage should land between roughly 20% and 70%. Above that the objective is
saturated and no optimiser can be distinguished from another; below it the
allocation decision does not matter. If 110 mm puts your network outside that
band, your network is not comparable to the six at the shared storm, and you
should say which storm you used.

## Doing it

```bash
python scripts/build_benchmark_data.py --source /path/to/your/dataset
```

or by hand:

```python
import lidbench as lb
from lidbench.zoning import kmeans_zones
import numpy as np, pandas as pd

xy = np.loadtxt("centroids.csv", delimiter=",")   # one row per subcatchment
zones = kmeans_zones(xy, n_zones=8, seed=0)
pd.DataFrame({"subcatchment": subs, "zone": zones}).to_csv(".../zones.csv", index=False)
```

Then point `LIDBENCH_DATA` at your copy of `data/` and it appears:

```bash
export LIDBENCH_DATA=/path/to/my/data
lidbench info
```

## Checking it

Run the benchmark's own consistency tests against your network:

```bash
pytest tests/test_networks.py -q
```

Then the two-run check from [`benchmark.md`](benchmark.md#verifying-your-install-reproduces-the-benchmark):
a zero design must return your `base_flood_m3`, and a full design must return
your `max_reduction_pct`. If either disagrees, the spec and the model are out of
step and nothing downstream is trustworthy.

## Contributing it back

Open a pull request with the four files, the provenance of the source model and
its licence, and the four measurements above with the code that produced them.
A network whose noise floor is not reported will not be merged.
