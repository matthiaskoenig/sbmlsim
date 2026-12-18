"""Layer metadata and operations for Python authoring.

The editor registers layers and functions by their PyTorch names in
`LAYERS` and `FUNCTIONS`. It checks input shapes and uses the symbolic
implementations to write SBML assignment rules. Network inference uses
the Rust kernels in sbmlsim-core.
"""

from sbmlsim.sciml.layers import (
    convolution,
    core,
    functions,
    normalization,
    pooling,
)
from sbmlsim.sciml.layers.registry import (
    FUNCTIONS,
    LAYERS,
    ArraySpec,
    FunctionType,
    LayerType,
)

__all__ = [
    "FUNCTIONS",
    "LAYERS",
    "ArraySpec",
    "FunctionType",
    "LayerType",
    "convolution",
    "core",
    "functions",
    "normalization",
    "pooling",
]
