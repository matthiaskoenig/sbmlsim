"""Validation and dispatch of PEtab pooling layers to Rust."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from sbmlsim.engine import core_module
from sbmlsim.sciml.backend import NUMPY_ONLY, Backend
from sbmlsim.sciml.layers.registry import as_tuple, layer_nd
from sbmlsim.sciml.layers.windows import add_batch


def pool_arguments(
    args: Mapping[str, Any], n: int
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Get the kernel size, the stride and the padding of a pooling layer.

    Args:
        args: the arguments of the layer.
        n: the number of spatial dimensions.

    Returns:
        `kernel_size`, `stride` (the kernel size when it is not given) and
        `padding` (default `0`), each per spatial axis.

    Raises:
        ValueError: if the kernel size or the stride is below 1, or if the
            padding is negative or larger than half of the kernel size, which
            PyTorch refuses as well. The limit is the kernel size and not its
            extent with the dilation.
    """
    kernel_size = as_tuple(args["kernel_size"], n)
    stride_arg = args.get("stride")
    stride = kernel_size if stride_arg is None else as_tuple(stride_arg, n)
    padding = as_tuple(args.get("padding", 0), n)
    if any(k < 1 for k in kernel_size):
        raise ValueError(f"kernel_size must be at least 1, got {kernel_size}")
    if any(s < 1 for s in stride):
        raise ValueError(f"stride must be at least 1, got {stride}")
    if any(p < 0 or p > k // 2 for p, k in zip(padding, kernel_size, strict=True)):
        raise ValueError(
            f"padding must be between 0 and half of kernel_size, got "
            f"padding={padding} and kernel_size={kernel_size}"
        )
    return kernel_size, stride, padding


def _register(kind: str) -> None:
    @layer_nd(kind + "{n}d", backends=NUMPY_ONLY)
    def forward(
        n: int,
        backend: Backend,
        args: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        x: np.ndarray,
    ) -> np.ndarray:
        """Check PyTorch options before passing one batch to the engine."""
        name = f"{kind}{n}d"
        options = dict(args)
        add_batch(x, n, kind)
        if args.get("return_indices", False):
            raise ValueError(f"{kind}: return_indices is not supported")
        if kind.startswith("Adaptive"):
            output = args.get("output_size")
            if output is None:
                raise ValueError(f"{kind}: output_size must be given")
            sizes = (output,) * n if isinstance(output, int) else tuple(output)
            if len(sizes) != n or (n == 1 and None in sizes):
                raise ValueError(f"{kind}: invalid output_size {sizes}")
        else:
            kernel, _, _ = pool_arguments(args, n)
            if kind == "MaxPool" and any(
                d < 1 for d in as_tuple(args.get("dilation", 1), n)
            ):
                raise ValueError("MaxPool: dilation must be at least 1")
            if kind == "AvgPool":
                divisor = args.get("divisor_override")
                if divisor is not None and (n == 1 or divisor == 0):
                    raise ValueError(f"{name}: invalid divisor_override {divisor}")
                if n == 3 and any(
                    m < k for m, k in zip(x.shape[-n:], kernel, strict=True)
                ):
                    raise ValueError(f"{name}: the kernel is larger than the input")
            if kind == "LPPool" and np.isinf(args["norm_type"]):
                options["norm_type"] = str(float(args["norm_type"]))
        return core_module("sciml").apply_layer(name, options, {}, x)


for _kind in ("MaxPool", "AvgPool", "LPPool", "AdaptiveMaxPool", "AdaptiveAvgPool"):
    _register(_kind)
