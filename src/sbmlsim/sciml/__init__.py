"""Run PEtab SciML models and standalone networks with sbmlsim-core.

Use `Problem.from_yaml(path)` for a reusable Rust problem or `predict` for
a standalone NN YAML and HDF5 weights. `PetabObjective` needs a native build
with Burn support. The Python objects for editing and exporting networks
are loaded on first use and require `sbmlsim[sciml-authoring]`.
"""

from typing import TYPE_CHECKING, Any

from sbmlsim.engine import core_module
from sbmlsim.sciml.errors import (
    NetworkCompilationError,
    NetworkError,
    NetworkHybridizationError,
    NetworkImportError,
    UnsupportedLayerError,
)

if TYPE_CHECKING:
    from sbmlsim_core.petab import Problem
    from sbmlsim_core.sciml import PetabObjective, predict

    from sbmlsim.sciml._authoring import (
        ALL_CONDITIONS,
        Hybridization,
        Network,
        NetworkInput,
        NetworkParameters,
        NetworkPattern,
        compile_network,
        compiled_path,
        element_id,
        input_id,
        network_fit_parameters,
        nominal_parameters,
        output_id,
        parse_io_id,
        unit_id,
    )
else:
    Problem = core_module("petab").Problem
    PetabObjective = core_module("sciml").PetabObjective
    predict = core_module("sciml").predict

__all__ = [
    "ALL_CONDITIONS",
    "Hybridization",
    "Network",
    "NetworkCompilationError",
    "NetworkError",
    "NetworkHybridizationError",
    "NetworkImportError",
    "NetworkInput",
    "NetworkParameters",
    "NetworkPattern",
    "PetabObjective",
    "Problem",
    "UnsupportedLayerError",
    "compile_network",
    "compiled_path",
    "element_id",
    "input_id",
    "network_fit_parameters",
    "nominal_parameters",
    "output_id",
    "parse_io_id",
    "predict",
    "unit_id",
]


def __getattr__(name: str) -> Any:
    """Keep the editor and its symbolic compiler out of the execution path."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from sbmlsim.sciml import _authoring
    except ModuleNotFoundError as err:
        if err.name != "petab_sciml":
            raise
        raise ImportError(
            f"{name} requires the Python authoring tools. "
            "Run pip install sbmlsim[sciml-authoring]"
        ) from err
    value = getattr(_authoring, name)
    globals()[name] = value
    return value
