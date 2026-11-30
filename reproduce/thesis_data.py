"""The sine benchmark exactly as the notebooks built it, plus the corrected test noise.

Source: Refactor_donn.ipynb cells 2-7 (identical in the other four notebooks; legacy/notebooks/).
Published numbers depend on every detail here, so the port is verbatim where it matters: the
evenly spaced x grid, the noise law that depends on the range arguments, `random_state=0` for
both sets, the in/out-of-range masks, and shuffled loaders of batch size 16.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader, TensorDataset

# cell 2
START, END, N_TRAIN, BATCH_SIZE = -7, 7, 300, 16
# cell 4
TEST_START, TEST_END, N_TEST = -10, 10, 200


def sample_dataset(start: int, end: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Verbatim port of cell 3.

    The notebook names the noise `sample_var`, but `stats.norm(mean, scale)` takes a standard
    deviation, so the noise standard deviation is |(|start| + |end|)/2 - |x|| / 16. With
    start, end = -7, 7 that is |7 - |x|| / 16: zero at x = +-7, largest (7/16) at x = 0.
    For the test call sample_dataset(-10, 10, 200) it becomes |10 - |x|| / 16, which is larger
    than the training noise at every shared x (ERRATA.md E-3).
    """
    np.random.seed(0)  # noqa: NPY002 - the notebook's line, kept (REPRO-4, deviation 1)
    x = np.linspace(start, end, n)
    sample_mean = [math.sin(i / 2) for i in x]
    sample_var = [abs((abs(start) + abs(end)) / 2 - abs(i)) / 16 for i in x]
    y = stats.norm(sample_mean, sample_var).rvs(random_state=0)
    return x, y


def training_noise_sd(x: np.ndarray) -> np.ndarray:
    """The training set's noise law, |7 - |x|| / 16, applied to any x (P-05, decided 2026-11-02)."""
    return np.abs((abs(START) + abs(END)) / 2 - np.abs(x)) / 16


def corrected_test_dataset(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Rung 4 (E-3): the same 200-point test grid, noise from the TRAINING law, its own stream.

    Two things change relative to `sample_dataset(-10, 10, 200)` and nothing else: the noise
    standard deviation follows the training law at every x, and the draw uses `seed` instead of
    the training set's `random_state=0`, so test noise is no longer a rescaled copy of the
    training noise.
    """
    x = np.linspace(TEST_START, TEST_END, N_TEST)
    mean = np.sin(x / 2)
    y = stats.norm(mean, training_noise_sd(x)).rvs(random_state=seed)
    return x, y


def in_range_mask(x: np.ndarray) -> np.ndarray:
    """Cell 5: the 'in-training-distribution' part of the test set, -7 <= x <= 7 (140 points)."""
    return (x >= START) & (x <= END)


def out_of_range_mask(x: np.ndarray) -> np.ndarray:
    """Cell 6: the 'out-of-training-distribution' part, -10 <= x < -7 or 7 < x <= 10 (60 points)."""
    return ((x >= TEST_START) & (x < START)) | ((x > END) & (x <= TEST_END))


@dataclass(frozen=True)
class TestSet:
    """One of the three evaluation sets the notebooks loop over (cell 11: full, oodd, idd)."""

    name: str  # "full", "in_range" or "out_of_range"
    x: np.ndarray
    y: np.ndarray

    @property
    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Cell 7: float32 column tensors, shape (n, 1)."""
        return torch.Tensor(self.x).unsqueeze(1), torch.Tensor(self.y).unsqueeze(1)

    def loader(self, generator: torch.Generator) -> DataLoader:
        """Cell 7: a shuffled loader of batch size 16 (the notebooks shuffle test loaders too)."""
        tx, ty = self.tensors
        return DataLoader(
            TensorDataset(tx, ty), batch_size=BATCH_SIZE, shuffle=True, generator=generator
        )


def published_test_sets() -> dict[str, TestSet]:
    """The three test sets as published: cell 4's draw, split by cells 5 and 6."""
    x, y = sample_dataset(TEST_START, TEST_END, N_TEST)
    return _split(x, y)


def corrected_test_sets(seed: int) -> dict[str, TestSet]:
    """The three test sets for rung 4, split the same way."""
    x, y = corrected_test_dataset(seed)
    return _split(x, y)


def _split(x: np.ndarray, y: np.ndarray) -> dict[str, TestSet]:
    inside, outside = in_range_mask(x), out_of_range_mask(x)
    return {
        "full": TestSet("full", x, y),
        "in_range": TestSet("in_range", x[inside], y[inside]),
        "out_of_range": TestSet("out_of_range", x[outside], y[outside]),
    }


def training_set() -> TestSet:
    """Cell 3's draw: 300 points on [-7, 7]."""
    x, y = sample_dataset(START, END, N_TRAIN)
    return TestSet("train", x, y)
