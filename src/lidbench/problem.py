# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""The optimisation problem: a design in, an objective out.

Every objective value reported by LIDBench comes from a SWMM run. The
surrogates in :mod:`lidbench.optimisers` are consulted only to decide which
design to simulate next, never to stand in for the simulator.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ._paths import work_dir
from .networks import Network, areas_from_x, cost_of, load_network
from .storms import DESIGN_DT_MIN, design_storm
from .swmmio import M3_PER_FT3, is_us_units, read_sections, report_errors, write_inp

#: Weight on the cost term of the single-objective formulation.
DEFAULT_LAMBDA = 0.30


@dataclass
class Result:
    """What one optimisation run produced."""

    network: str
    optimiser: str
    seed: int
    n_evals: int
    X: np.ndarray = field(repr=False)
    F: np.ndarray = field(repr=False)
    wall_s: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def best_f(self) -> float:
        """Best (lowest) objective value reached."""
        return float(np.min(self.F))

    @property
    def best_x(self) -> np.ndarray:
        """The design that reached it."""
        return np.asarray(self.X[int(np.argmin(self.F))], dtype=float)

    @property
    def history(self) -> np.ndarray:
        """Running best objective after each evaluation."""
        return np.minimum.accumulate(np.asarray(self.F, dtype=float))

    def to_dict(self) -> Dict[str, Any]:
        return dict(network=self.network, optimiser=self.optimiser, seed=self.seed,
                    n_evals=self.n_evals, best_f=self.best_f,
                    best_x=self.best_x.tolist(), wall_s=self.wall_s, **self.meta)


class Problem:
    """A benchmark network wrapped as a box-constrained minimisation problem.

    Parameters
    ----------
    network
        Network name or a :class:`~lidbench.networks.Network`.
    lam
        Weight on the cost term. The paper uses 0.30 for every single-objective
        run; the bi-objective formulation removes the weighting entirely, so no
        conclusion rests on this value.
    cache
        Cache objective values by design hash. SWMM is deterministic for a
        given input file, so a repeated design costs nothing the second time.
        Cached evaluations still count against ``n_evals`` in a run, because an
        optimiser that re-proposes a design has spent an iteration.
    keep_inp
        Keep the generated ``.inp`` and ``.rpt`` files instead of deleting them
        after each evaluation. Useful for auditing a single design, expensive
        for a 150-evaluation run.

    Notes
    -----
    The objective is

    .. math:: J(x) = V_{flood}(x) / V_{flood}(0) + \\lambda\\, C(x) / C_{max}

    Both terms are dimensionless and bounded near [0, 1], which makes objective
    values comparable across networks that differ by two orders of magnitude in
    absolute flood volume. ``J = 1`` means no better than doing nothing.
    """

    def __init__(self, network: str | Network, *, lam: float = DEFAULT_LAMBDA,
                 cache: bool = True, keep_inp: bool = False,
                 work: Optional[Path] = None) -> None:
        self.network = load_network(network) if isinstance(network, str) else network
        self.lam = float(lam)
        self.keep_inp = bool(keep_inp)
        self._cache: Dict[str, Dict[str, float]] = {} if cache else None
        self._work = Path(work) if work is not None else work_dir() / self.network.name
        self._work.mkdir(parents=True, exist_ok=True)
        self.n_calls = 0
        self._intensity = design_storm()
        self.storm_label = "design storm"
        sections, _ = read_sections(self.network.inp_path)
        self._us = is_us_units(sections)

    # -- interface expected by the optimisers --------------------------------

    @property
    def D(self) -> int:
        return self.network.D

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(self.D), np.ones(self.D)

    def __call__(self, x: Sequence[float]) -> float:
        return self.evaluate(x)["J"]

    # -- evaluation ----------------------------------------------------------

    @staticmethod
    def _key(x: np.ndarray) -> str:
        return hashlib.sha256(np.round(np.asarray(x, float), 9).tobytes()).hexdigest()[:16]

    def evaluate(self, x: Sequence[float]) -> Dict[str, float]:
        """Simulate one design and return its objective and its components.

        Returns a dict with ``J``, ``flood_m3``, ``peak_flood_cms``, ``cost``,
        ``cost_frac``, ``flood_frac`` and ``wall_s``.
        """
        x = np.asarray(x, dtype=float).ravel()
        self.n_calls += 1
        key = self._key(x)
        if self._cache is not None and key in self._cache:
            return dict(self._cache[key])

        areas = areas_from_x(self.network, x)
        cost = cost_of(self.network, areas)
        inp = self._work / f"{self.network.name}_{key}.inp"
        write_inp(self.network.inp_path, inp, areas,
                  intensity=self._intensity, dt_min=DESIGN_DT_MIN,
                  window_h=self.network.window_h, us_units=self._us)
        try:
            sim = self._run_swmm(inp)
        finally:
            if not self.keep_inp:
                for suffix in (".inp", ".rpt", ".out"):
                    p = Path(str(inp).replace(".inp", suffix))
                    p.unlink(missing_ok=True)

        flood_frac = sim["flood_m3"] / self.network.base_flood_m3
        cost_frac = cost / self.network.cost_max if self.network.cost_max > 0 else 0.0
        out = dict(J=flood_frac + self.lam * cost_frac,
                   flood_m3=sim["flood_m3"], peak_flood_cms=sim["peak_flood_cms"],
                   cost=cost, cost_frac=cost_frac, flood_frac=flood_frac,
                   wall_s=sim["wall_s"])
        if self._cache is not None:
            self._cache[key] = dict(out)
        return out

    def _run_swmm(self, inp: Path) -> Dict[str, float]:
        try:
            from pyswmm import Nodes, Simulation
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "evaluating a design needs pyswmm: pip install 'lidbench[swmm]'. "
                "Zoning, scoring, storms and the reference tables work without it."
            ) from exc

        rpt = str(inp).replace(".inp", ".rpt")
        out = str(inp).replace(".inp", ".out")
        k = M3_PER_FT3 if self._us else 1.0
        t0 = time.perf_counter()
        total = 0.0
        peak = 0.0
        try:
            with Simulation(str(inp), rpt, out) as sim:
                nodes = Nodes(sim)
                node_list = [nodes[n.nodeid] for n in nodes]
                last = sim.start_time
                for _ in sim:
                    now = sim.current_time
                    dt = (now - last).total_seconds()
                    last = now
                    f = sum(n.flooding for n in node_list)
                    total += f * dt
                    peak = max(peak, f)
        except Exception as exc:
            errs = report_errors(inp)
            raise RuntimeError(
                f"SWMM failed on {self.network.name}: {exc}"
                + (f"\nreport errors:\n{errs}" if errs else "")
            ) from exc
        return dict(wall_s=time.perf_counter() - t0,
                    flood_m3=total * k, peak_flood_cms=peak * k)

    def set_storm(self, intensity, *, label: str | None = None) -> Problem:
        """Evaluate against a different rainfall series from here on.

        Use this to re-simulate designs across the rainfall ensemble. The
        objective cache is keyed on the design alone, so it is cleared: the same
        design under a different storm is a different answer.

        Pass ``None`` to go back to the benchmark design storm.

        Returns ``self``, so calls chain.
        """
        self._intensity = design_storm() if intensity is None else np.asarray(
            intensity, dtype=float).ravel()
        self.storm_label = label or ("design storm" if intensity is None else "custom")
        if self._cache is not None:
            self._cache.clear()
        return self

    # -- bi-objective form ---------------------------------------------------

    def evaluate_multi(self, x: Sequence[float]) -> np.ndarray:
        """Return ``[flood_frac, cost_frac]`` with no weighting applied."""
        r = self.evaluate(x)
        return np.array([r["flood_frac"], r["cost_frac"]], dtype=float)

    # -- reporting -----------------------------------------------------------

    def describe(self) -> str:
        n = self.network
        return json.dumps(dict(
            network=n.name, label=n.label, D=n.D, zones=n.n_zones,
            window_h=n.window_h, noise_pct=n.noise_pct,
            base_flood_m3=n.base_flood_m3, s_per_eval=n.s_per_eval,
            cost_max=n.cost_max, lam=self.lam,
        ), indent=2)
