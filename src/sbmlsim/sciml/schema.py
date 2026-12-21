"""Editable PEtab SciML network descriptions and array files."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, Field

from sbmlsim._optional import optional

ALL_CONDITION_IDS = "0"
ARRAY = "array"


class Input(BaseModel):
    """An input of the network."""

    input_id: str


class Layer(BaseModel):
    """A named module and its constructor arguments."""

    layer_id: str
    layer_type: str
    args: dict[str, Any] | None = None


class Node(BaseModel):
    """One operation in the forward pass of the network."""

    name: str
    op: str
    target: str
    args: list[Any] | None = None
    kwargs: dict[str, Any] | None = None


class NNModel(BaseModel):
    """The graph stored in an NN YAML file, independent of its weights."""

    nn_model_id: str
    inputs: list[Input]
    layers: list[Layer]
    forward: list[Node]

    @classmethod
    def from_yaml(cls, path: Path) -> NNModel:
        """Read a network architecture."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def to_yaml(self, path: Path) -> None:
        """Write the architecture in the order of the forward pass."""
        data = self.model_dump(mode="json", exclude_none=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


class NeuralNetConfig(BaseModel):
    """The network file and its execution phase in a PEtab problem."""

    location: Path
    pre_initialization: bool
    format: str


class SciMLConfig(BaseModel, extra="allow"):
    """The sciml extension in the problem YAML."""

    version: str = "0.1.0"
    required: bool = True
    array_files: list[Path] = Field(default_factory=list)
    hybridization_files: list[Path] = Field(default_factory=list)
    neural_networks: dict[str, NeuralNetConfig] = Field(default_factory=dict)


@dataclass(frozen=True)
class HybridizationRow:
    """Assign a PEtab formula or network output to a target."""

    target_id: str
    target_value: str

    @classmethod
    def read_table(cls, path: Path) -> Iterable[HybridizationRow]:
        """Read the hybridization table without interpreting its formulas."""
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if not {"targetId", "targetValue"}.issubset(reader.fieldnames or ()):
                raise ValueError(f"Expected targetId and targetValue in '{path}'")
            for row in reader:
                if not row["targetId"]:
                    raise ValueError(
                        f"Missing targetId in '{path}' at line {reader.line_num}"
                    )
                yield cls(row["targetId"], row["targetValue"] or "")

    @staticmethod
    def write_table(rows: Iterable[HybridizationRow], path: Path) -> None:
        """Write the hybridization table in PEtab column order."""
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("targetId", "targetValue"))
            writer.writerows((row.target_id, row.target_value) for row in rows)


type Weights = Mapping[str, Mapping[str, np.ndarray]]


@dataclass
class ArrayData:
    """Network weights and condition-specific inputs in their stored layout."""

    pytorch_format: bool
    parameters: dict[str, Weights] = field(default_factory=dict)
    inputs: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)

    @classmethod
    def from_hdf5(cls, path: Path) -> ArrayData:
        """Read numeric data while preserving array dimensions and scalar values."""
        with optional("io", "h5py"):
            import h5py

        def arrays(group: h5py.Group) -> dict[str, np.ndarray]:
            result = {}
            for name, dataset in group.items():
                if (
                    not isinstance(dataset, h5py.Dataset)
                    or dataset.dtype.kind not in "biuf"
                ):
                    raise ValueError(
                        f"Expected a numeric dataset at {group.name}/{name}"
                    )
                result[name] = np.asarray(dataset)
            return result

        def groups(group: h5py.Group) -> Iterable[tuple[str, h5py.Group]]:
            for name, child in group.items():
                if not isinstance(child, h5py.Group):
                    raise ValueError(f"Expected a group at {group.name}/{name}")
                yield name, child

        with h5py.File(path, "r") as data:
            layout = data["metadata/pytorch_format"]
            if (
                not isinstance(layout, h5py.Dataset)
                or layout.shape != ()
                or layout[()] not in (0, 1)
            ):
                raise ValueError("metadata/pytorch_format must be a scalar boolean")
            result = cls(pytorch_format=bool(layout[()]))
            for name, group in groups(data):
                if name == "parameters":
                    result.parameters = {
                        sid: {
                            layer: arrays(values) for layer, values in groups(network)
                        }
                        for sid, network in groups(group)
                    }
                elif name == "inputs":
                    result.inputs = {
                        key: arrays(values) for key, values in groups(group)
                    }
            return result

    def to_hdf5(self, path: Path | BytesIO) -> None:
        """Write weights and inputs for both PEtab export and Rust prediction."""
        with optional("io", "h5py"):
            import h5py

        with h5py.File(path, "w") as data:
            data["metadata/pytorch_format"] = self.pytorch_format
            for sid, layers in self.parameters.items():
                for layer, arrays in layers.items():
                    for name, value in arrays.items():
                        data[f"parameters/{sid}/{layer}/{name}"] = value
            for key, arrays in self.inputs.items():
                for condition, value in arrays.items():
                    data[f"inputs/{key}/{condition}"] = value
