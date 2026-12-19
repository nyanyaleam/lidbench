# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Heteroscedastic response across the rainfall ensemble.

A design optimised against one storm is not yet a reliability statement. Flood
response across the 32-member ensemble is strongly design-dependent *in its
variance*, not only in its mean: observed spread across storms rises
monotonically with coverage, by roughly a factor of thirty from no intervention
to full conversion. A constant-variance Gaussian process cannot represent that,
and fitted to the same data it returns essentially no relationship between
predicted and observed spread.

:class:`MLHGP` implements the most-likely heteroscedastic Gaussian process of
Kersting et al. (2007): two coupled Gaussian processes, one for the mean
response and one for the log of the local noise variance, fitted alternately
until the noise estimates stop moving.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Tuple

import numpy as np


def _gp(seed: int, alpha: float | np.ndarray = 1e-6):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5)
              + WhiteKernel(1e-6, (1e-12, 1e-1)))
    return GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True,
                                    n_restarts_optimizer=2, random_state=seed)


@dataclass
class MLHGP:
    """Most-likely heteroscedastic Gaussian process.

    Parameters
    ----------
    n_iter
        Alternating fits of the mean and noise processes.
    seed
        Random state for both processes.

    Attributes
    ----------
    calibration_
        Ratio of observed to predicted residual spread after fitting. 1.0 would
        mean the stated uncertainty is exactly right; above 1.0 means the model
        is over-confident by that factor and its bands should be widened before
        they are read as reliability statements.
    """

    n_iter: int = 5
    seed: int = 0
    _mean = None
    _noise = None
    calibration_: float = float("nan")

    def fit(self, X: np.ndarray, Y: np.ndarray) -> MLHGP:
        """Fit to ``X`` (n, d) designs and ``Y`` (n, m) ensemble responses.

        ``Y[i, j]`` is the response of design ``i`` under ensemble member ``j``.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        if len(X) != len(Y):
            raise ValueError(f"{len(X)} designs but {len(Y)} response rows")
        y = Y.mean(axis=1)
        emp_var = Y.var(axis=1, ddof=1) if Y.shape[1] > 1 else np.full(len(Y), 1e-8)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._mean = _gp(self.seed).fit(X, y)
            for _ in range(max(1, self.n_iter)):
                resid = y - self._mean.predict(X)
                target = np.log(np.maximum(0.5 * resid ** 2 + emp_var, 1e-12))
                self._noise = _gp(self.seed + 1).fit(X, target)
                var = np.exp(self._noise.predict(X))
                self._mean = _gp(self.seed, alpha=np.maximum(var, 1e-10)).fit(X, y)
            resid = y - self._mean.predict(X)
        pred_sd = np.sqrt(np.exp(self._noise.predict(X)))
        self.calibration_ = float(np.std(resid) / max(np.mean(pred_sd), 1e-12))
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return the predicted mean response and its standard deviation."""
        if self._mean is None or self._noise is None:
            raise RuntimeError("call fit() first")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        mu = self._mean.predict(X)
        sd = np.sqrt(np.maximum(np.exp(self._noise.predict(X)), 0.0))
        return mu, sd

    def probability_below(self, X: np.ndarray, target: float) -> np.ndarray:
        """Probability that the response falls at or below ``target``.

        This is the form a design decision needs: not "how much flooding does
        this design produce" but "how often does it meet the design target".
        """
        from scipy.stats import norm
        mu, sd = self.predict(X)
        return norm.cdf((float(target) - mu) / np.maximum(sd, 1e-12))
