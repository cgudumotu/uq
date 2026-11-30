"""The published sigma formulas, verbatim, next to the corrected one; the bands; the coverage count.

Published (ERRATA.md E-1, E-2), one formula per notebook, applied to the samples from
`thesis_predict`. `std(..., ddof=1)` is NumPy's spelling of `torch.std`, which the notebooks used
(both divide by S - 1).

    SNN   Refactor_snn   cell 9   sigma = sqrt(var)                                  one pass
    DONN  Refactor_donn  cell 9   sigma = sqrt(std(means)) + sqrt(mean(noise_vars))  E-1
    DENN  Refactor_denn  cell 10  sigma = sqrt(std(means)); noise_vars never read    E-2
    BNN   Refactor_bnn   cell 11  sigma = std(preds)                                 no noise term
    MCDO  Refactor_mcdnn cell 10  sigma = std(preds)                                 no noise term

Corrected (MISSION MATH-1, one function for every model): sigma = uqcalibrate.total_std, which
is sqrt(mean(noise_vars) + var(means)). For the two models with no noise output it reduces to the
population standard deviation of the samples and is reported as epistemic-only (MODEL-3).
`total_std` divides the disagreement term by S, not S - 1 (MATH-1a); for the DONN's 50 passes
that is a factor sqrt(50/49) = 1.01 on the epistemic part, recorded here so that rung 2 of the
ladder is read as "the law of total variance, in the package's convention".

Bands: published = mean +/- 2 sigma (ERRATA.md E-4); corrected = mean +/- 1.96 sigma (MATH-2).
Coverage counts a point as inside when it is on the boundary, exactly as the notebooks did
(`>= lower` and `<= upper`); `uqcalibrate.coverage` does the same.
"""

from __future__ import annotations

import statistics

import numpy as np

import uqcalibrate as uqc

Z_PUBLISHED = 2.0  # every notebook: `lower_bound = mu - 2 * sigma`
Z_CORRECT = statistics.NormalDist().inv_cdf(
    0.975
)  # 1.959964, the same constant uqcalibrate uses (MATH-2)


def published_sigma(model: str, means: np.ndarray, noise_vars: np.ndarray | None) -> np.ndarray:
    """The notebook's own sigma for `model` in {"snn", "donn", "denn", "bnn", "mcdo"}."""
    if model == "snn":
        return np.sqrt(noise_vars[0])
    if model == "donn":
        return np.std(means, axis=0, ddof=1) ** (1 / 2) + np.mean(noise_vars, axis=0) ** (1 / 2)
    if model == "denn":
        return np.std(means, axis=0, ddof=1) ** (1 / 2)
    if model in ("bnn", "mcdo"):
        return np.std(means, axis=0, ddof=1)
    raise ValueError(model)


def corrected_sigma(model: str, means: np.ndarray, noise_vars: np.ndarray | None) -> np.ndarray:
    """uqcalibrate.total_std for every model; zeros stand in for a missing noise output."""
    if noise_vars is None:  # bnn, mcdo: epistemic only
        noise_vars = np.zeros_like(means)
    return uqc.total_std(means, noise_vars)


def predicted_mean(means: np.ndarray) -> np.ndarray:
    """Every notebook: `means = torch.stack(mus).mean(axis=0)` (for one pass, the pass itself)."""
    return means.mean(axis=0)


def coverage_percent(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z: float) -> float:
    """Percentage of points with mu - z*sigma <= y <= mu + z*sigma, boundaries inside (cell 9)."""
    lower, upper = mu - z * sigma, mu + z * sigma
    count = np.sum((y >= lower) & (y <= upper))
    return float(count / y.shape[0] * 100)


def band_width(sigma: np.ndarray, z: float) -> float:
    """Mean width of the band, 2 z sigma, averaged over the test points."""
    return float(np.mean(2 * z * sigma))
