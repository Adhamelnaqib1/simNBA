"""Synthetic data with planted effects, shared by the model tests."""

import numpy as np
from numpy.typing import NDArray


def planted_gaussians(
    n: int,
    centers: NDArray[np.float64],
    scale: float,
    seed: int = 42,
    weights: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Draw ``n`` rows from isotropic Gaussians around ``centers``.

    ``weights`` are the mixing proportions (uniform if omitted). Returns ``(X, labels)``.
    """
    rng = np.random.default_rng(seed)
    k = centers.shape[0]
    if weights is None:
        p = np.full(k, 1.0 / k)
    else:
        p = np.asarray(weights, dtype=float) / np.sum(weights)
    labels = rng.choice(k, size=n, p=p).astype(np.int64)
    x = centers[labels] + rng.normal(scale=scale, size=(n, centers.shape[1]))
    return x, labels
