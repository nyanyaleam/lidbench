# Examples

Runnable scripts, cheapest first. Scripts marked **needs SWMM** require
`pip install "lidbench[swmm]"`.

| script | what it shows | cost |
|---|---|---|
| `01_quickstart.py` | the benchmark, one run, one score | ~1 min, needs SWMM |
| `02_add_your_own_optimiser.py` | registering and scoring a new method | ~2 min, needs SWMM |
| `03_explore_without_swmm.py` | zoning, storms, scoring, reference tables | seconds |
| `04_reproduce_paper_results.py` | the full experiment | 20 min to 50 h, needs SWMM |
| `05_warm_start_ablation.py` | does the priority bias help or hurt? | ~30 min, needs SWMM |
| `06_rainfall_uncertainty.py` | single-storm design to reliability statement | ~10 min, needs SWMM |

Run any of them from the repository root:

```bash
python examples/01_quickstart.py
```
