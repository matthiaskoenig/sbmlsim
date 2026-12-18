"""The architecture and the arrays of a neural network.

`Network` holds the architecture of a network as the `NNModel` of
`petab_sciml`, i.e. the content of the NN YAML, and the arrays of its layers
in the PyTorch layout. `Network.forward` runs it in sbmlsim-core.

Every element of an array has an id, `<net>__<layer>__<array>__<index>` with
the PyTorch index of the element and `_` between the axes, e.g.
`net1__layer1__weight__0_1`. The units of the nodes of the forward pass, the
inputs and the outputs have ids of the same form:

| entity | id | function |
| --- | --- | --- |
| element of an array | `net1__layer1__weight__0_1` | `element_id` |
| unit of a node | `net1__tanh_1__3` | `unit_id` |
| input | `net1__input0__1`, `net1__input0` for the array | `input_id` |
| output | `net1__output0__0` | `output_id` |

Every id is a valid SBML `SId`, the compilation of a network into a model
and the hybridization of a problem share these functions.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Any

import h5py
import numpy as np
import yaml
from petab_sciml import ArrayData, ArrayDataStandard, NNModel, NNModelStandard

from sbmlsim.engine import core_module
from sbmlsim.sciml.backend import ALL_BACKENDS, BackendKind
from sbmlsim.sciml.errors import NetworkImportError, UnsupportedLayerError
from sbmlsim.sciml.interpreter import (
    CALL_FUNCTION,
    CALL_METHOD,
    CALL_MODULE,
    OUTPUT,
    PLACEHOLDER,
    _effective_kwargs,
    _signature,
)
from sbmlsim.sciml.layers import FUNCTIONS, LAYERS, ArraySpec

logger = logging.getLogger(__name__)

#: the arrays of a network: layer id -> array name -> values
NetworkParameters = dict[str, dict[str, np.ndarray]]

#: the arrays of a network which cannot be changed: read-only views
FrozenParameters = Mapping[str, Mapping[str, np.ndarray]]

#: separator of the parts of an id
ID_SEPARATOR = "__"

#: separator of the axes of the index of an id
INDEX_SEPARATOR = "_"


#: the characters of an id which are not part of an SBML `SId`
_NOT_SID = re.compile(r"[^A-Za-z0-9_]")

#: an SBML `SId`
_SID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

#: id of an element -> layer id, array name and PyTorch index
ParameterIds = dict[str, tuple[str, str, tuple[int, ...]]]


def element_id(network: str, layer: str, array: str, index: tuple[int, ...]) -> str:
    """Get the id of an element of an array.

    Args:
        network: id of the network.
        layer: id of the layer.
        array: name of the array, e.g. `weight`.
        index: the PyTorch index of the element.

    Returns:
        The id, e.g. `net1__layer1__weight__0_1`. A character which is not
        part of an SBML `SId` is replaced by `_`, e.g. the dot in the id of a
        layer of a nested module.
    """
    sid = ID_SEPARATOR.join(
        [network, layer, array, INDEX_SEPARATOR.join(str(i) for i in index)]
    )
    return _NOT_SID.sub("_", sid)


def index_id(index: tuple[int, ...]) -> str:
    """Get the part of an id which is the index of an element.

    Args:
        index: the PyTorch index of the element, empty for a value without
            axes.

    Returns:
        The axes joined by `_`, e.g. `0_1`, and `0` for a value without axes.

    Raises:
        ValueError: if an axis of the index is negative.
    """
    if any(i < 0 for i in index):
        raise ValueError(f"The index {index} has a negative axis")
    return INDEX_SEPARATOR.join(str(int(i)) for i in index) if index else "0"


def unit_id(network: str, node: str, index: tuple[int, ...]) -> str:
    """Get the id of a unit of a node of the forward pass.

    Args:
        network: id of the network.
        node: name of the node.
        index: the index of the unit in the value of the node.

    Returns:
        The id, e.g. `net1__tanh_1__3`. A character which is not part of an
        SBML `SId` is replaced by `_`.
    """
    return _NOT_SID.sub("_", ID_SEPARATOR.join([network, node, index_id(index)]))


def _io_id(network: str, kind: str, k: int, index: tuple[int, ...] | None) -> str:
    """Get the id of an input or an output, see `input_id` and `output_id`."""
    if k < 0:
        raise ValueError(f"Network '{network}': the {kind} '{k}' is negative")
    parts = [network, f"{kind}{int(k)}"]
    if index is not None:
        parts.append(index_id(index))
    return _NOT_SID.sub("_", ID_SEPARATOR.join(parts))


def input_id(network: str, k: int, index: tuple[int, ...] | None = None) -> str:
    """Get the id of an input of a network or of an element of it.

    Args:
        network: id of the network.
        k: the position of the input in the inputs of the forward pass.
        index: the index of the element, `None` for the input as an array.

    Returns:
        The id, e.g. `net1__input0__1` for an element and `net1__input0` for
        the array.

    Raises:
        ValueError: if the position or an axis of the index is negative.
    """
    return _io_id(network, "input", k, index)


def output_id(network: str, k: int, index: tuple[int, ...]) -> str:
    """Get the id of an element of an output of a network.

    Args:
        network: id of the network.
        k: the position of the output in the outputs of the forward pass.
        index: the index of the element.

    Returns:
        The id, e.g. `net1__output0__0`.

    Raises:
        ValueError: if the position or an axis of the index is negative.
    """
    return _io_id(network, "output", k, index)


def parse_io_id(
    network: str, kind: str, sid: str
) -> tuple[int, tuple[int, ...] | None]:
    """Read the position and the index from the id of an input or an output.

    Args:
        network: id of the network.
        kind: `input` or `output`.
        sid: the id, e.g. `net1__input0__1` or `net1__input0`.

    Returns:
        The position and the index of the element, `None` as index for an
        id without one, i.e. for an input as an array.

    Raises:
        ValueError: if the id is not the id of an input or output of the
            network.
    """
    # an id has one spelling: ascii digits without leading zeros
    number = "(?:0|[1-9][0-9]*)"
    pattern = re.compile(
        rf"{re.escape(network)}{ID_SEPARATOR}{kind}(?P<k>{number})"
        rf"(?:{ID_SEPARATOR}(?P<index>{number}(?:{INDEX_SEPARATOR}{number})*))?"
    )
    match = pattern.fullmatch(sid)
    if match is None:
        raise ValueError(
            f"Network '{network}': '{sid}' is not the id of an {kind}, which is "
            f"'{network}{ID_SEPARATOR}{kind}<k>{ID_SEPARATOR}<index>', e.g. "
            f"'{_io_id(network, kind, 0, (1,))}'"
        )
    index = match.group("index")
    return (
        int(match.group("k")),
        None if index is None else tuple(int(i) for i in index.split(INDEX_SEPARATOR)),
    )


def copy_parameters(
    parameters: Mapping[str, Mapping[str, np.ndarray]],
) -> NetworkParameters:
    """Copy the arrays of a network.

    Args:
        parameters: the arrays, layer id -> array name -> values.

    Returns:
        A copy which shares no array with the original.
    """
    return {
        layer: {name: np.array(array, dtype=float) for name, array in arrays.items()}
        for layer, arrays in parameters.items()
    }


def _rebuild_network(
    sid: str, model: NNModel, parameters: NetworkParameters
) -> Network:
    """Create a network from the arguments of `Network.__reduce__`.

    Args:
        sid: id of the network.
        model: the architecture.
        parameters: the arrays.

    Returns:
        The network.
    """
    return Network(sid=sid, model=model, parameters=parameters)


def load_array_data(path: Path) -> ArrayData:
    """Read an array file.

    Args:
        path: the HDF5 file.

    Returns:
        The arrays of the file.

    Raises:
        NetworkImportError: if the file does not exist, cannot be read or is
            not an array file.
    """
    if not path.is_file():
        raise NetworkImportError(f"The array file '{path}' does not exist")
    try:
        data = ArrayDataStandard.load_data(str(path))
    except (OSError, KeyError, TypeError, ValueError) as err:
        raise NetworkImportError(
            f"The array file '{path}' cannot be read: {err}"
        ) from err
    if not isinstance(data, ArrayData):
        raise NetworkImportError(f"'{path}' is not an array file")
    return data


@dataclass(frozen=True, eq=False)
class Network:
    """The architecture and the arrays of one network.

    A network is validated when it is created: the id, the forward pass and
    the nominal values are checked against the architecture, and every layer
    needs an implementation. A network does not change afterwards: its
    attributes cannot be assigned, the mappings of `parameters` cannot be
    changed and its arrays cannot be written, so the structures derived from
    them (`array_specs`, `used_layers`, `parameter_ids`) are computed once and
    stay true. The arrays are copies of the ones the network was built from.
    The `model` is shared and not copied, it must not be changed after the
    network was created, the derived structures would not follow. A network
    with other nominal values is a new network, e.g.
    `dataclasses.replace(network, parameters=...)`. A copy of a network
    (`copy.deepcopy`, pickle of any protocol) is created again from its id,
    architecture and arrays, so it is validated and frozen like the original.

    Two networks are equal when they have the same id, the same architecture
    and the same arrays, which is what the round trip of a problem and the
    pickling of a fit compare. The hash is the one of the id only, networks of
    one id are equal or differ in the architecture or the arrays.

    Attributes:
        sid: id of the network, an SBML `SId` which is the `nn_model_id` of
            the model.
        model: the architecture, i.e. the content of the NN YAML.
        parameters: the nominal values of the arrays in the PyTorch layout,
            layer id -> array name -> values.
    """

    sid: str
    model: NNModel
    parameters: FrozenParameters = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the network.

        Raises:
            NetworkImportError: if the id is not an SBML `SId` or not the id
                of the model, if the forward pass does not fit the layers, if
                the arguments of a layer do not give its arrays, or if a
                nominal value does not fit its array.
            UnsupportedLayerError: if a layer has no implementation.
        """
        if not _SID.fullmatch(self.sid):
            raise NetworkImportError(
                f"Network '{self.sid}': the id is not an SBML SId, i.e. a letter "
                f"or '_' followed by letters, digits and '_'"
            )
        if self.model.nn_model_id != self.sid:
            raise NetworkImportError(
                f"Network '{self.sid}': the architecture has the id "
                f"'{self.model.nn_model_id}', the ids must agree"
            )
        self.check_forward()
        self.check_arrays(self.parameters, complete=False)
        # Bytes provide immutable backing, so callers cannot restore writes
        # with setflags. Mutable replacements remain ordinary copied arrays.
        parameters = {
            layer: {
                name: np.frombuffer(
                    np.asarray(array, dtype=float).tobytes(), dtype=float
                ).reshape(np.shape(array))
                for name, array in arrays.items()
            }
            for layer, arrays in self.parameters.items()
        }
        object.__setattr__(
            self,
            "parameters",
            MappingProxyType(
                {
                    layer: MappingProxyType(arrays)
                    for layer, arrays in parameters.items()
                }
            ),
        )

    def __reduce__(self) -> tuple[Any, ...]:
        """Reduce the network to its arguments.

        A copy (`copy.deepcopy`, pickle) is created by the constructor, so it
        is validated and its arrays are read-only for every protocol, and it
        computes its derived structures on first use.

        Returns:
            The function which creates the network and its arguments, the
            arrays as plain dictionaries.
        """
        return _rebuild_network, (
            self.sid,
            self.model,
            {layer: dict(arrays) for layer, arrays in self.parameters.items()},
        )

    def __eq__(self, other: object) -> bool:
        """Check whether two networks have the same architecture and arrays.

        Args:
            other: the object the network is compared with.

        Returns:
            Whether the ids, the architectures and the arrays are equal, the
            arrays element by element.
        """
        if not isinstance(other, Network):
            return NotImplemented
        if self.sid != other.sid or self.model != other.model:
            return False
        if self.parameters.keys() != other.parameters.keys():
            return False
        for layer, arrays in self.parameters.items():
            others = other.parameters[layer]
            if arrays.keys() != others.keys():
                return False
            if not all(np.array_equal(a, others[name]) for name, a in arrays.items()):
                return False
        return True

    def __hash__(self) -> int:
        """Get the hash of the id, equal networks have the same id."""
        return hash(self.sid)

    @classmethod
    def from_files(
        cls, yaml_path: Path, array_path: Path | None = None, sid: str | None = None
    ) -> Network:
        """Read a network from its NN YAML and its array file.

        The arrays of a file with `metadata/pytorch_format` false are stored
        in the column major layout, i.e. with the axes in the reverse order,
        and are permuted into the PyTorch layout.

        Args:
            yaml_path: the NN YAML.
            array_path: the HDF5 file with the arrays of the network. Without
                it the network has no values, which a problem sets.
            sid: id of the network, the `nn_model_id` of the YAML when `None`.
                The arrays are read from the group of this id.

        Returns:
            The network.

        Raises:
            NetworkImportError: if a file does not exist or cannot be read, if
                the network is not valid (see `Network`), if the array file
                has no arrays for the network, or if an array does not belong
                to a layer or does not have the shape of the layer.
            UnsupportedLayerError: if the network has a layer without an
                implementation.
        """
        if not yaml_path.is_file():
            raise NetworkImportError(f"The NN YAML '{yaml_path}' does not exist")
        try:
            model = NNModelStandard.load_data(str(yaml_path))
        except (yaml.YAMLError, TypeError, ValueError) as err:
            raise NetworkImportError(f"'{yaml_path}' is not a NN YAML: {err}") from err
        if not isinstance(model, NNModel):
            raise NetworkImportError(f"'{yaml_path}' is not a NN YAML")
        if sid is not None:
            model = model.model_copy(update={"nn_model_id": sid})
        network = cls(sid=model.nn_model_id, model=model)
        if array_path is None:
            return network
        return cls(
            sid=network.sid, model=model, parameters=network.read_arrays(array_path)
        )

    def read_arrays(self, array_path: Path) -> NetworkParameters:
        """Read the arrays of the network from an array file.

        An empty array is an array the file does not provide, which is how a
        file leaves out the arrays a problem sets.

        Args:
            array_path: the HDF5 file.

        Returns:
            The arrays in the PyTorch layout, not checked against the
            architecture; a network created with them checks them.

        Raises:
            NetworkImportError: if the file does not exist, cannot be read or
                has no arrays for the network.
        """
        data = load_array_data(array_path)
        if self.sid not in data.parameters:
            raise NetworkImportError(
                f"Network '{self.sid}': the array file '{array_path}' has no "
                f"parameters of the network, it has {sorted(data.parameters)}"
            )
        pytorch_format = data.metadata.pytorch_format
        if not pytorch_format:
            logger.info(
                "Network '%s': the arrays of '%s' are permuted into the PyTorch layout",
                self.sid,
                array_path,
            )
        parameters: NetworkParameters = {}
        for layer, arrays in data.parameters[self.sid].items():
            for name, values in arrays.items():
                array = np.asarray(values, dtype=float)
                if array.size == 0:
                    continue
                if not pytorch_format:
                    array = np.ascontiguousarray(array.T)
                parameters.setdefault(layer, {})[name] = array
        return parameters

    def check_forward(self) -> None:
        """Check the forward pass against the layers.

        Raises:
            NetworkImportError: if a `call_module` node calls a layer the
                network does not have, or if an output node does not have one
                argument, the output or the list of the outputs.
        """
        layer_ids = {layer.layer_id for layer in self.model.layers}
        for node in self.model.forward:
            if node.op == CALL_MODULE and node.target not in layer_ids:
                raise NetworkImportError(
                    f"Network '{self.sid}', node '{node.name}': '{node.target}' "
                    f"is not a layer of the network, the layers are "
                    f"{sorted(layer_ids)}"
                )
            if node.op == OUTPUT and len(node.args or []) != 1:
                raise NetworkImportError(
                    f"Network '{self.sid}', node '{node.name}': the output node "
                    f"has {len(node.args or [])} arguments, expected one argument "
                    f"with the outputs"
                )

    @cached_property
    def _array_specs(self) -> dict[str, dict[str, ArraySpec]]:
        """Get the arrays of every layer, computed once."""
        specs: dict[str, dict[str, ArraySpec]] = {}
        for layer in self.model.layers:
            layer_type = LAYERS.get(layer.layer_type)
            if layer_type is None:
                raise UnsupportedLayerError(
                    self.sid,
                    layer.layer_id,
                    layer.layer_type,
                    "the layer is not implemented",
                )
            args = layer.args or {}
            try:
                specs[layer.layer_id] = layer_type.arrays(args)
            except KeyError as err:
                raise NetworkImportError(
                    f"Network '{self.sid}', layer '{layer.layer_id}': the layer "
                    f"'{layer.layer_type}' needs the argument {err}, the "
                    f"arguments are {args}"
                ) from err
            except (TypeError, ValueError) as err:
                raise NetworkImportError(
                    f"Network '{self.sid}', layer '{layer.layer_id}': the "
                    f"arguments {args} do not fit the layer "
                    f"'{layer.layer_type}': {err}"
                ) from err
        return specs

    def array_specs(self) -> dict[str, dict[str, ArraySpec]]:
        """Get the arrays of every layer of the network.

        Returns:
            The arrays of the layers, layer id -> array name -> shape and
            kind, in the order of the layers. The layers were checked when the
            network was created.
        """
        return {layer: dict(specs) for layer, specs in self._array_specs.items()}

    @cached_property
    def _used_layers(self) -> tuple[str, ...]:
        """Get the ids of the layers the forward pass calls, computed once."""
        used: dict[str, None] = {}
        for node in self.model.forward:
            if node.op == CALL_MODULE:
                used[node.target] = None
        return tuple(used)

    def used_layers(self) -> list[str]:
        """Get the ids of the layers the forward pass calls, in its order."""
        return list(self._used_layers)

    def backends(self) -> frozenset[BackendKind]:
        """Get the backends which evaluate every node of the forward pass.

        This is about the evaluation of the nodes: the layers and functions
        of the forward pass, not the layers the network defines and does not
        call.

        Returns:
            The backends all layers and functions of the forward pass support.

        Raises:
            UnsupportedLayerError: if a node has no implementation.
        """
        layers = {layer.layer_id: layer for layer in self.model.layers}
        backends = ALL_BACKENDS
        for node in self.model.forward:
            if node.op == CALL_MODULE:
                name = layers[node.target].layer_type
                supported = LAYERS.get(name)
            elif node.op in (CALL_FUNCTION, CALL_METHOD):
                name = node.target
                supported = FUNCTIONS.get(name)
            else:
                continue
            if supported is None:
                raise UnsupportedLayerError(
                    self.sid, node.name, name, "it is not implemented"
                )
            backends = backends & supported.backends
        return backends

    def check_arrays(
        self, parameters: Mapping[str, Mapping[str, np.ndarray]], complete: bool = True
    ) -> None:
        """Check arrays against the architecture.

        Args:
            parameters: the arrays, layer id -> array name -> values.
            complete: whether every required array of a layer of the forward
                pass must be there.

        Raises:
            NetworkImportError: if an array does not belong to a layer of the
                network, does not have the shape of the layer, holds a value
                which is not finite or, with `complete`, is missing.
        """
        specs = self._array_specs
        for layer, arrays in parameters.items():
            if layer not in specs:
                raise NetworkImportError(
                    f"Network '{self.sid}': arrays are given for the layer "
                    f"'{layer}', the layers are {sorted(specs)}"
                )
            for name, array in arrays.items():
                if name not in specs[layer]:
                    raise NetworkImportError(
                        f"Network '{self.sid}', layer '{layer}': the array "
                        f"'{name}' is not an array of the layer, the arrays "
                        f"are {sorted(specs[layer])}"
                    )
                shape = specs[layer][name].shape
                if np.shape(array) != shape:
                    raise NetworkImportError(
                        f"Network '{self.sid}', layer '{layer}': the array "
                        f"'{name}' has the shape {np.shape(array)}, the "
                        f"layer needs {shape}"
                    )
                if not np.all(np.isfinite(array)):
                    raise NetworkImportError(
                        f"Network '{self.sid}', layer '{layer}': the array "
                        f"'{name}' holds values which are not finite"
                    )
        if not complete:
            return
        self._check_required_arrays(parameters)

    def _check_required_arrays(
        self, parameters: Mapping[str, Mapping[str, np.ndarray]]
    ) -> None:
        """Check that the arrays the forward pass needs are given."""
        specs = self._array_specs
        for layer in self._used_layers:
            for name, spec in specs[layer].items():
                if spec.required and name not in parameters.get(layer, {}):
                    raise NetworkImportError(
                        f"Network '{self.sid}', layer '{layer}': the array "
                        f"'{name}' has no values. A network is not "
                        f"initialized with random values, the array file or "
                        f"the problem must provide them"
                    )

    def _check_nominal_arrays(self) -> None:
        """Check metadata without rescanning immutable nominal storage."""
        for layer, arrays in self.parameters.items():
            for name, array in arrays.items():
                shape = self._array_specs[layer][name].shape
                if array.shape != shape or array.dtype != np.dtype(float):
                    raise NetworkImportError(
                        f"Network '{self.sid}', layer '{layer}': the immutable "
                        f"array '{name}' must have shape {shape} and dtype float64, "
                        f"got shape {array.shape} and dtype {array.dtype}"
                    )
        self._check_required_arrays(self.parameters)

    def forward(
        self, *inputs: np.ndarray, parameters: NetworkParameters | None = None
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the network with sbmlsim-core, in evaluation mode.

        Args:
            *inputs: the inputs in the PyTorch layout, one per input of the
                forward pass.
            parameters: the arrays the network is evaluated with, the nominal
                values when `None`.

        Returns:
            The outputs of the network, arrays which share no memory with the
            inputs.

        Raises:
            NetworkImportError: if an array of a layer is missing or has the
                wrong shape.
            UnsupportedLayerError: if a layer or function has no
                implementation.
            ValueError: if the inputs do not fit the network.
        """
        arrays = self.parameters if parameters is None else parameters
        if arrays is self.parameters:
            self._check_nominal_arrays()
        else:
            self.check_arrays(arrays)
        count = sum(n.op == PLACEHOLDER for n in self.model.forward)
        if len(inputs) != count:
            raise ValueError(
                f"Network '{self.sid}': {len(inputs)} inputs were given for the {count} inputs"
            )
        core = core_module("sciml")
        if self._chain:
            value = inputs[0]
            for node, kind, options, layer in self._chain:
                try:
                    value = core.apply_layer(
                        kind, options, dict(arrays.get(layer, {})), value
                    )
                except ValueError as err:
                    raise ValueError(
                        f"Network '{self.sid}', node '{node}': {err}"
                    ) from err
                if not np.isfinite(value).all():
                    raise ValueError(
                        f"Network '{self.sid}', node '{node}': result is not a finite number"
                    )
            return (value,)
        weights = (
            self._weights if arrays is self.parameters else self._encode_weights(arrays)
        )
        try:
            return core.predict(self._graph, inputs, weights)
        except ValueError as err:
            target = str(err).split(":", 1)[0].split(" (", 1)[0]
            node = next(
                (n.name for n in self.model.forward if n.target == target), target
            )
            raise ValueError(f"Network '{self.sid}', node '{node}': {err}") from err

    @cached_property
    def _model_data(self) -> dict[str, Any]:
        """Encode tensor references as operands and Python literals as options."""
        model = self.model.model_dump(mode="json", exclude_none=True)
        for node in model["forward"]:
            args = node.setdefault("args", [])
            kwargs = _effective_kwargs(node.get("kwargs", {}))
            target = node["target"]
            if node["op"] == CALL_MODULE and kwargs:
                raise UnsupportedLayerError(
                    self.sid,
                    node["name"],
                    target,
                    f"unexpected options {sorted(kwargs)}",
                )
            if node["op"] not in (CALL_FUNCTION, CALL_METHOD):
                continue
            if target not in FUNCTIONS:
                raise UnsupportedLayerError(
                    self.sid, node["name"], target, "the function is not implemented"
                )
            try:
                bound = _signature(FUNCTIONS[target].function).bind(
                    None, *args, **kwargs
                )
            except TypeError as err:
                raise UnsupportedLayerError(
                    self.sid, node["name"], target, str(err)
                ) from err
            bound.apply_defaults()
            _, operand, *options = bound.arguments.items()
            node.update(args=[operand[1]], kwargs=dict(options))
            if target in ("concat", "concatenate"):
                node["target"] = "cat"
        model["inputs"] = [
            {"input_id": node["name"]}
            for node in model["forward"]
            if node["op"] == PLACEHOLDER
        ]
        return model

    @cached_property
    def _graph(self) -> bytes:
        """Use the native graph interpreter for branching and multi-input models."""
        return json.dumps(self._model_data, allow_nan=False).encode()

    @cached_property
    def _chain(self) -> list[tuple[str, str, dict[str, Any], str]]:
        """Bind sequential layers once and pass updated weights directly to Rust."""
        layers = {layer.layer_id: layer for layer in self.model.layers}
        steps = self._model_data["forward"]
        if len(steps) < 3 or steps[0]["op"] != PLACEHOLDER or steps[-1]["op"] != OUTPUT:
            return []
        previous = steps[0]["name"]
        chain = []
        for step in steps[1:-1]:
            if step["args"] != [previous]:
                return []
            target = step["target"]
            if step["op"] == CALL_MODULE:
                layer = layers[target]
                if layer.layer_type == "Bilinear":
                    return []
                kind, options, key = layer.layer_type, layer.args or {}, target
            elif step["op"] in (CALL_METHOD, CALL_FUNCTION) and target != "cat":
                kind, options, key = target, step["kwargs"], ""
            else:
                return []
            previous = step["name"]
            chain.append((previous, kind, options, key))
        return chain if steps[-1]["args"] == [previous] else []

    def _encode_weights(self, arrays: FrozenParameters) -> bytes | None:
        """Pack the editor's arrays in the interchange layout accepted by core."""
        if not any(arrays.values()):
            return None
        buffer = BytesIO()
        with h5py.File(buffer, "w") as data:
            data["metadata/pytorch_format"] = True
            for layer, params in arrays.items():
                for name, value in params.items():
                    data[f"parameters/{self.sid}/{layer}/{name}"] = value
        return buffer.getvalue()

    @cached_property
    def _weights(self) -> bytes | None:
        """Reuse the immutable nominal weights across predictions."""
        return self._encode_weights(self.parameters)

    @cached_property
    def _parameter_ids(self) -> ParameterIds:
        """Get the ids of the elements which are parameters, computed once."""
        ids: ParameterIds = {}
        for layer, specs in self._array_specs.items():
            for name, spec in specs.items():
                if not spec.trainable:
                    continue
                for index in np.ndindex(spec.shape):
                    sid = element_id(self.sid, layer, name, index)
                    if sid in ids:
                        raise NetworkImportError(
                            f"Network '{self.sid}': the elements {ids[sid]} "
                            f"and {(layer, name, index)} have the id '{sid}'"
                        )
                    ids[sid] = (layer, name, index)
        return ids

    def parameter_ids(self) -> ParameterIds:
        """Get the ids of the elements of the arrays which are parameters.

        The ids follow from the architecture, so they exist for an array
        without values as well. The running statistics of a normalization
        layer are not parameters.

        Returns:
            id of the element -> layer id, array name and PyTorch index, in
            the order of the layers, the arrays and the row major order of the
            elements.

        Raises:
            NetworkImportError: if two elements have the same id, which the
                ids of two layers such as `block.0` and `block_0` cause.
        """
        return dict(self._parameter_ids)

    def with_values(self, values: Mapping[str, float]) -> NetworkParameters:
        """Get the arrays with the values of some elements replaced.

        Args:
            values: id of the element -> value.

        Returns:
            A copy of the nominal values with the elements replaced. The
            network is not changed.

        Raises:
            NetworkImportError: if an id is not the id of an element of the
                network, if a value is not finite, or if an element of an
                array without nominal values is set.
        """
        ids = self._parameter_ids
        parameters = copy_parameters(self.parameters)
        for sid, value in values.items():
            if sid not in ids:
                raise NetworkImportError(
                    f"Network '{self.sid}': '{sid}' is not the id of an element"
                )
            if not np.isfinite(value):
                raise NetworkImportError(
                    f"Network '{self.sid}': the value '{value}' of '{sid}' is "
                    f"not finite"
                )
            layer, name, index = ids[sid]
            if name not in parameters.get(layer, {}):
                raise NetworkImportError(
                    f"Network '{self.sid}', layer '{layer}': the array "
                    f"'{name}' has no values, '{sid}' cannot be set"
                )
            parameters[layer][name][index] = value
        return parameters
