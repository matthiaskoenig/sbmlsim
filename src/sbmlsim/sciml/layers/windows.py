"""Input rank validation shared by the numerical layers."""

import numpy as np


def add_batch(x: np.ndarray, n: int, name: str) -> tuple[np.ndarray, bool]:
    """Add the batch axis to an input without one.

    Args:
        x: input of shape `(N, C, *spatial)` or `(C, *spatial)`.
        n: the number of spatial dimensions.
        name: the name of the layer, for the message of the error.

    Returns:
        The input of shape `(N, C, *spatial)` and whether the axis was added.

    Raises:
        ValueError: if the input has neither `n + 1` nor `n + 2` axes.
    """
    if x.ndim == n + 1:
        return x[np.newaxis], True
    if x.ndim == n + 2:
        return x, False
    raise ValueError(
        f"{name}: the input has {x.ndim} axes, expected {n + 1} (C and {n} "
        f"spatial axes) or {n + 2} (N, C and {n} spatial axes)"
    )
