"""The nominal values and the fit parameters of a network.

An entry can describe the network (`net1`), a layer (`net1.layer1`), an
array (`net1.layer1.weight`) or an element (`net1.layer1.weight[0,1]`).
The most specific entry wins. This lets a problem freeze one weight while
estimating the others, or reset selected weights to their array file values.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping

import numpy as np

from sbmlsim.fit.objects import EXTERNAL_PREFIX, FitParameter, Prior
from sbmlsim.fit.options import ParameterScaleType
from sbmlsim.sciml.errors import NetworkImportError
from sbmlsim.sciml.network import Network, NetworkParameters, copy_parameters

logger = logging.getLogger(__name__)

#: separator of the network, the layer and the array in the key of an entry
KEY_SEPARATOR = "."

#: the unit of the elements of a network
ELEMENT_UNIT = "dimensionless"


def covered_arrays(network: Network, key: str) -> tuple[int, list[tuple[str, str]]]:
    """Get the arrays an entry covers.

    Args:
        network: the network.
        key: the network (`net1`), a layer (`net1.layer1`) or an array
            (`net1.layer1.weight`).

    Returns:
        How specific the entry is (0 for the network, 1 for a layer, 2 for an
        array) and the arrays as pairs of layer id and array name. Only the
        arrays which are parameters are covered, i.e. not the running
        statistics of a normalization layer.

    Raises:
        NetworkImportError: if the key does not name the network, one of its
            layers or one of their arrays.
    """
    specs = {
        layer: [name for name, spec in arrays.items() if spec.trainable]
        for layer, arrays in network.array_specs().items()
    }
    if key == network.sid:
        return 0, [(layer, name) for layer, names in specs.items() for name in names]

    prefix = network.sid + KEY_SEPARATOR
    if key.startswith(prefix):
        rest = key[len(prefix) :]
        # the id of a layer may hold the separator, so the layer is tried first
        if rest in specs:
            return 1, [(rest, name) for name in specs[rest]]
        layer, _, name = rest.rpartition(KEY_SEPARATOR)
        if layer in specs and name in specs[layer]:
            return 2, [(layer, name)]
    raise NetworkImportError(
        f"Network '{network.sid}': '{key}' is not the network, a layer or an "
        f"array of it. The layers and their arrays are {specs}"
    )


def resolve_entries[T](
    network: Network, entries: Mapping[str, T]
) -> dict[tuple[str, str], T]:
    """Resolve the entries of a problem to the arrays of a network.

    Args:
        network: the network.
        entries: key of the entry -> value, see `covered_arrays`.

    Returns:
        layer id and array name -> the value of the most specific entry which
        covers the array. An array no entry covers is not part of it.

    Raises:
        NetworkImportError: if a key does not name the network, a layer or an
            array.
    """
    covered = {key: covered_arrays(network, key) for key in entries}
    resolved: dict[tuple[str, str], T] = {}
    # the network first and the arrays last, so the more specific entry wins
    for key in sorted(entries, key=lambda key: covered[key][0]):
        for array in covered[key][1]:
            resolved[array] = entries[key]
    return resolved


class _Entries[T]:
    """Resolve whole arrays once and store only the indexed exceptions."""

    def __init__(self, network: Network, entries: Mapping[str, T]) -> None:
        self.elements: dict[tuple[str, str, tuple[int, ...]], T] = {}
        groups: dict[str, T] = {}
        specs = network.array_specs()
        for key, value in entries.items():
            match = re.fullmatch(r"(.+)\[(\d+(?:,\d+)*)\]", key)
            if match is None:
                groups[key] = value
                continue
            array, indices = match.groups()
            layer, _, name = array.removeprefix(network.sid + KEY_SEPARATOR).rpartition(
                KEY_SEPARATOR
            )
            spec = specs.get(layer, {}).get(name)
            if (
                not array.startswith(network.sid + KEY_SEPARATOR)
                or spec is None
                or not spec.trainable
            ):
                raise NetworkImportError(
                    f"Network '{network.sid}': unknown parameter array '{array}'"
                )
            index = tuple(int(i) for i in indices.split(","))
            if len(index) != len(spec.shape) or any(
                i >= n for i, n in zip(index, spec.shape, strict=True)
            ):
                raise NetworkImportError(
                    f"Network '{network.sid}': index of '{key}' outside shape {spec.shape}"
                )
            if (layer, name, index) in self.elements:
                raise NetworkImportError(
                    f"Network '{network.sid}': duplicate element '{key}'"
                )
            self.elements[layer, name, index] = value
        self.arrays = resolve_entries(network, groups)

    def get(self, layer: str, name: str, index: tuple[int, ...], default: T) -> T:
        """Get the most specific value or the default for an uncovered element."""
        return self.elements.get(
            (layer, name, index), self.arrays.get((layer, name), default)
        )


def nominal_parameters(
    network: Network, values: Mapping[str, float | None] | None = None
) -> NetworkParameters:
    """Get the nominal values of the arrays of a network.

    Args:
        network: the network with the values of its array file.
        values: key of the entry -> value of every element the entry covers,
            including individual elements. A value of `None` selects the original
            array file even when a less specific entry gives a number.

    Returns:
        The arrays in the PyTorch layout. The network is not changed.

    Raises:
        NetworkImportError: if a key does not name the network, a layer or an
            array, if a value is not finite, or if an array of a layer of the
            forward pass has values neither in the array file nor in
            `values`.
    """
    parameters = copy_parameters(network.parameters)
    specs = network.array_specs()
    entries = _Entries(network, values or {})
    for (layer, name), value in entries.arrays.items():
        if value is None:
            continue
        if not np.isfinite(value):
            raise NetworkImportError(
                f"Network '{network.sid}', layer '{layer}': the value "
                f"'{value}' of the array '{name}' is not finite"
            )
        parameters.setdefault(layer, {})[name] = np.full(
            specs[layer][name].shape, float(value)
        )
    for (layer, name, index), value in entries.elements.items():
        if value is None:
            original = network.parameters.get(layer, {}).get(name)
            if original is None:
                raise NetworkImportError(
                    f"Network '{network.sid}': missing array '{layer}.{name}'"
                )
            value = float(original[index])
        arrays = parameters.setdefault(layer, {})
        if name not in arrays:
            # check_arrays rejects missing entries if the overrides are incomplete.
            arrays[name] = np.full(specs[layer][name].shape, np.nan)
        arrays[name][index] = value
    network.check_arrays(parameters, complete=True)
    return parameters


def network_fit_parameters(
    network: Network,
    estimate: Mapping[str, bool],
    bounds: Mapping[str, tuple[float, float]],
    external: bool = False,
    *,
    scales: Mapping[str, ParameterScaleType] | None = None,
    priors: Mapping[str, Prior | None] | None = None,
) -> list[FitParameter]:
    """Create the fit parameters of the estimated elements of a network.

    Entries apply to a network, layer, array or individual element. The
    most specific entry wins regardless of row order.

    The nominal values of the elements are the values the network carries,
    which are the start values of the estimated elements and the values of
    the frozen ones. They are set on the network, not here, so that the
    network a hybridization runs is the network the fit parameters describe:
    `dataclasses.replace(network, parameters=nominal_parameters(network,
    values))`.

    The elements of a layer which the forward pass does not call are left
    out: the outputs of the network do not depend on them, so a fit cannot
    estimate them.

    Args:
        network: the network with the nominal values of its elements.
        estimate: key of the entry -> whether the elements are estimated. An
            element no entry covers is not estimated.
        bounds: key of the entry -> lower and upper bound of the elements. An
            estimated element no entry covers is not bounded.
        external: whether the elements are not entities of a model, which is
            the case for a network which runs before the simulation. The
            target of such a parameter is `sciml:<id>`. The elements of a
            network which is compiled into a model are entities of it.
        scales: the optimization scale of each entry, linear by default.
        priors: the independent prior of each element of an entry.

    Returns:
        One parameter per estimated element, named by the id of the element,
        with the nominal value as start value, the selected scale and the unit
        `dimensionless`, in the order of `Network.parameter_ids`.

    Raises:
        NetworkImportError: if a key does not name the network, a layer or an
            array, or if an estimated element has no nominal value.
        ValueError: if a nominal value is outside of its bounds.
    """
    parameters = nominal_parameters(network)
    estimated = _Entries(network, estimate)
    bounded = _Entries(network, bounds)
    scaled = _Entries(network, scales or {})
    prior = _Entries(network, priors or {})

    ids = network.parameter_ids()
    used = set(network.used_layers())
    unused = sorted(
        {
            layer
            for layer, name, index in ids.values()
            if layer not in used and estimated.get(layer, name, index, False)
        }
    )
    if unused:
        logger.warning(
            "Network '%s': the layers %s are not called by the forward pass, "
            "their elements are not estimated",
            network.sid,
            unused,
        )
    fit_parameters: list[FitParameter] = []
    for sid, (layer, name, index) in ids.items():
        if layer not in used or not estimated.get(layer, name, index, False):
            continue
        if name not in parameters.get(layer, {}):
            raise NetworkImportError(
                f"Network '{network.sid}', layer '{layer}': the array "
                f"'{name}' is estimated and has no nominal values"
            )
        lower, upper = bounded.get(layer, name, index, (-np.inf, np.inf))
        fit_parameters.append(
            FitParameter(
                pid=sid,
                start_value=float(parameters[layer][name][index]),
                lower_bound=lower,
                upper_bound=upper,
                unit=ELEMENT_UNIT,
                target=f"{EXTERNAL_PREFIX}{sid}" if external else None,
                scale=scaled.get(layer, name, index, ParameterScaleType.LINEAR),
                prior=prior.get(layer, name, index, None),
            )
        )
    logger.info(
        "Network '%s': %d of %d elements are estimated",
        network.sid,
        len(fit_parameters),
        len(ids),
    )
    return fit_parameters
