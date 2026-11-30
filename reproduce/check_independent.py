"""An independent check of the numbers ERRATA.md quotes, recomputed from the saved samples.

    python -m reproduce.check_independent      # from the repository root; needs only NumPy

compare.py builds comparison.md with the same code that produced the numbers, so it cannot catch a
mistake in that code. This script recomputes them with its own, deliberately separate code: the
test data are rebuilt from the original notebook's `sample_dataset` (Refactor_donn cell 3), and
the sigma formulas are written out again below instead of being imported from sigma.py or
uqcalibrate.

It prints four results:

1. Table 32, re-run and corrected columns: the largest difference from comparison.md.
2. How much wider the published DONN bands are than the corrected ones (ERRATA.md E-1, Effect).
3. Rung 4 (E-3) on 21 draws of the corrected test set, seeds 1 to 21. run_all.py scores rung 4 on
   one draw (seed 1) with fresh stochastic passes; this script reuses the saved samples, so its
   seed-1 value can differ from comparison.md by a point that sits at the band edge.
4. The coverage a perfect model of the training data reaches on the published test set (E-3).
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).parent / "output"
MODELS = ("snn", "donn", "denn", "bnn", "mcdo")
TEST_SETS = ("full", "in_range", "out_of_range")
RUNS = 10
Z_PUBLISHED = 2.0  # every notebook: mu +/- 2 sigma
Z_95 = 1.959964  # the 97.5% point of the standard normal, for a true 95% band


def sample_dataset(
    start: float,
    end: float,
    n: int,
    seed: int = 0,
    noise_sd: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refactor_donn cell 3, written out again: an even grid, sin(x/2), noise set by the range.

    The notebook draws `stats.norm(mean, sd).rvs(random_state=seed)`. SciPy computes that as
    mean + sd * RandomState(seed).standard_normal(n), so NumPy alone gives the same numbers.
    `noise_sd` replaces the notebook's noise law; rung 4 passes the training law.
    """
    x = np.linspace(start, end, n)
    mean = np.array([math.sin(i / 2) for i in x])
    if noise_sd is None:
        sd = np.array([abs((abs(start) + abs(end)) / 2 - abs(i)) / 16 for i in x])
    else:
        sd = noise_sd(x)
    draws = np.random.RandomState(seed).standard_normal(n)  # noqa: NPY002 - SciPy's own stream
    return x, mean + sd * draws, mean


def training_noise_sd(x: np.ndarray) -> np.ndarray:
    """The training set's noise law, |7 - |x|| / 16 (ERRATA.md E-3)."""
    return np.abs(7 - np.abs(x)) / 16


def published_sigma(model: str, means: np.ndarray, noise_vars: np.ndarray) -> np.ndarray:
    """The notebooks' sigma formulas (ERRATA.md E-2). ddof=1 matches torch.std."""
    if model == "snn":
        return np.sqrt(noise_vars[0])
    if model == "donn":
        return np.std(means, axis=0, ddof=1) ** 0.5 + np.mean(noise_vars, axis=0) ** 0.5
    if model == "denn":
        return np.std(means, axis=0, ddof=1) ** 0.5
    return np.std(means, axis=0, ddof=1)  # bnn, mcdo: no noise output


def corrected_sigma(means: np.ndarray, noise_vars: np.ndarray) -> np.ndarray:
    """Law of total variance: the square root of (variance of the means + mean noise variance)."""
    noise = np.mean(noise_vars, axis=0) if noise_vars.size else 0.0
    return np.sqrt(np.var(means, axis=0) + noise)


def coverage(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z: float) -> float:
    """Percent of points with mu - z*sigma <= y <= mu + z*sigma; edges count as inside."""
    return 100 * float(np.mean((y >= mu - z * sigma) & (y <= mu + z * sigma)))


def load(model: str, test_set: str, run: int) -> tuple[np.ndarray, np.ndarray]:
    """The predictive samples run_all.py saved: means and noise variances, one row per pass."""
    saved = np.load(OUTPUT / "samples" / f"{model}_{test_set}_run{run}.npz")
    return saved["means"], saved["noise_vars"]


def table32_from_comparison() -> dict[tuple[str, str], tuple[float, float]]:
    """(re-run, corrected) for each model and test set, read from comparison.md's first table."""
    models = {
        "Simple NN": "snn",
        "Deep operator NN": "donn",
        "Deep ensemble": "denn",
        "Bayesian NN": "bnn",
        "MC dropout": "mcdo",
    }
    test_sets = {
        "full test set": "full",
        "within training range": "in_range",
        "outside training range": "out_of_range",
    }
    text = (OUTPUT / "comparison.md").read_text(encoding="utf-8")
    first_table = text.split("## The DONN")[0]
    values = {}
    for line in first_table.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0] in models and cells[1] in test_sets:
            rerun = float(cells[4].split("±")[0])
            corrected = float(cells[5].split("±")[0])
            values[(models[cells[0]], test_sets[cells[1]])] = (rerun, corrected)
    return values


def main() -> None:
    x, y, true_mean = sample_dataset(-10, 10, 200)
    inside = (x >= -7) & (x <= 7)
    masks = {"full": np.full(x.shape, True), "in_range": inside, "out_of_range": ~inside}

    # 1. Table 32: re-run (published sigma) and corrected (total variance), band = 2 sigma
    expected = table32_from_comparison()
    largest = 0.0
    for model in MODELS:
        for test_set in TEST_SETS:
            rerun, corrected = [], []
            for run in range(RUNS):
                means, noise_vars = load(model, test_set, run)
                mu, y_set = means.mean(axis=0), y[masks[test_set]]
                sigma_published = published_sigma(model, means, noise_vars)
                sigma_corrected = corrected_sigma(means, noise_vars)
                rerun.append(coverage(y_set, mu, sigma_published, Z_PUBLISHED))
                corrected.append(coverage(y_set, mu, sigma_corrected, Z_PUBLISHED))
            want_rerun, want_corrected = expected[(model, test_set)]
            largest = max(
                largest,
                abs(statistics.mean(rerun) - want_rerun),
                abs(statistics.mean(corrected) - want_corrected),
            )
    print(f"1. Table 32: 30 values recomputed, largest difference from comparison.md {largest:.3f}")

    # 2. DONN band width on the full test set, published formula over corrected
    ratios = []
    for run in range(RUNS):
        means, noise_vars = load("donn", "full", run)
        published = np.mean(published_sigma("donn", means, noise_vars))
        ratios.append(float(published / np.mean(corrected_sigma(means, noise_vars))))
    print(
        f"2. DONN band width, published / corrected: {statistics.mean(ratios):.2f}x on average, "
        f"{min(ratios):.2f}x to {max(ratios):.2f}x over {RUNS} runs"
    )

    # 3. Rung 4 on 21 draws of the corrected test set: training noise law, band = 1.96 sigma
    by_seed = {test_set: [] for test_set in TEST_SETS}
    for seed in range(1, 22):
        _, y_rung4, _ = sample_dataset(-10, 10, 200, seed=seed, noise_sd=training_noise_sd)
        for test_set in TEST_SETS:
            per_run = []
            for run in range(RUNS):
                means, noise_vars = load("donn", test_set, run)
                sigma = corrected_sigma(means, noise_vars)
                y_set = y_rung4[masks[test_set]]
                per_run.append(coverage(y_set, means.mean(axis=0), sigma, Z_95))
            by_seed[test_set].append(statistics.mean(per_run))
    for test_set, values in by_seed.items():
        others = values[1:]
        print(
            f"3. Rung 4, {test_set}: seed 1 {values[0]:.2f}; seeds 2-21 mean "
            f"{statistics.mean(others):.1f}, from {min(others):.1f} to {max(others):.1f}"
        )

    # 4. A perfect model of the training data: the true curve with the training noise law
    perfect = coverage(y, true_mean, training_noise_sd(x), Z_PUBLISHED)
    print(f"4. Perfect model, band 2 sigma, published test set: {perfect:.1f}% of points inside")


if __name__ == "__main__":
    main()
