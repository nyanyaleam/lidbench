# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [0.1.0] - 2026-01-01

First public release, accompanying the Environmental Modelling & Software
submission.

### Added
- Six-network benchmark with fixed zoning, buildable-area constraints, cost
  model, design storm and per-network simulation windows.
- Measured numerical noise floor for every network, used as the tie criterion.
- Seven single-objective optimisers behind one interface: `random`, `ga`,
  `pso`, `cmaes`, `bogp`, `turbo`, `dycors`.
- Two bi-objective optimisers: `nsga2` and `mobo`.
- Scoring module: gap to best known design, tie rate, exact Mann-Whitney U with
  Holm correction, Vargha-Delaney A12, mean rank, Nemenyi critical distance,
  hypervolume.
- Reference results for all seven optimisers on all six networks, so a new
  method can be scored without re-running the baselines.
- Heteroscedastic Gaussian process (MLH-GP) for rainfall-ensemble reliability.
- Command line interface: `lidbench info`, `lidbench run`, `lidbench score`.
