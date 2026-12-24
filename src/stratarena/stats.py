"""Statistics shared by the arena, the held-out validation and the scripts."""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

IndexMatrix = npt.NDArray[np.int64]


def resample_indices(rng: np.random.Generator, n: int, samples: int) -> IndexMatrix:
    """Bootstrap index matrix of shape ``(samples, n)``.

    Reusing one matrix for every strategy evaluated on the same instances makes the
    intervals paired, so differences between strategies are not inflated by the
    variance between instances.
    """
    return rng.integers(0, n, size=(samples, n))


def mean_ci(values: Sequence[float], idx: IndexMatrix) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval of ``values``."""
    arr = np.asarray(values, dtype=float)
    means = arr[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(low), float(high)


def wilson(successes: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval of a proportion; sensible even at 0 or ``n`` successes."""
    if n <= 0:
        raise ValueError("need at least one trial")
    z = 1.959964
    p = successes / n
    middle = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, middle - half), min(1.0, middle + half)
