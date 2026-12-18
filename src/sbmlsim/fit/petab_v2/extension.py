"""The `sbmlsim` extension of a PEtab v2 problem.

PEtab v2 problems carry extensions, i.e., a block in the YAML of the problem
which a tool reads if it knows it and ignores if it does not. The `sbmlsim`
extension holds what the tables of PEtab do not express, see
`sbmlsim.fit.petab_v2.gaps`: the units, the settings of the fit, what a fit
does with a mapping and the simulation behind every experiment.

The extension is `required`, because the settings it carries are the objective
of the fit: a tool which does not know it has to reject the problem rather than
fit the same data with another objective without saying so. A round trip
through `sbmlsim` keeps the fit it started from, and
`to_petab(..., required_extension=False)` writes a problem which other tools
read and fit with the objective PEtab defines.
"""

import importlib.util
import os
from collections.abc import Collection, Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from petab.v2.extensions import ExtensionConfig
from pydantic import Field, field_validator

from sbmlsim.simulation.definition import check_seed

#: id of the extension, the key of the block in the YAML of the problem
EXTENSION_ID = "sbmlsim"

#: id of the extension of PEtab SciML, i.e. of the neural networks of a
#: hybrid problem, see `sbmlsim.fit.petab_v2.sciml`
SCIML_EXTENSION_ID = "sciml"

#: the extra of `sbmlsim` which reads the extension of PEtab SciML
SCIML_EXTRA = "pip install sbmlsim[sciml-authoring]"

#: the extensions the reader interprets without an extra. A problem which
#: requires another one is rejected, see `known_extensions` and
#: `check_extensions`
KNOWN_EXTENSIONS: frozenset[str] = frozenset({EXTENSION_ID})

#: what a problem is of its fit, `SbmlsimExtension.role`
ProblemRole = Literal["fit", "training", "validation"]

#: the roles of `ProblemRole`
PROBLEM_ROLES: tuple[str, ...] = ("fit", "training", "validation")

#: version of the extension, raised when the block changes; a problem of
#: another version is refused (`extension_of`), it is exported again. 0.7.0
#: carries the setting `count_weighting` in `settings` and the count of every
#: measurement of a fit mapping weighted by the counts of its rows, `counts` of
#: its observable. 0.8.0 has no setting `variable_step_size` in `settings`.
#: 0.9.0 carries the seed of the draws of distrib, `draw_seed`. 0.10.0 carries
#: the start of the curve of a mapping which starts before its data, `start` of
#: its observable.
EXTENSION_VERSION = "0.10.0"


def plain(value: Any) -> Any:
    """Get a value of the extension as the plain types of python.

    The YAML of a problem is written by the safe dumper of PyYAML, which
    represents only the plain types: an enum member, e.g. the id of a
    selection of a `StrEnum` of an experiment, is its value, a numpy number
    is the number of python, an array and a tuple are lists and the keys of
    a mapping are converted as well.

    Args:
        value: the value, numbers, strings, enums, sequences, mappings and
            arrays.

    Returns:
        The value of plain types.

    Raises:
        TypeError: for a value of another type, which YAML cannot write.
    """
    if isinstance(value, Enum):
        return plain(value.value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Mapping):
        return {plain(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    raise TypeError(
        f"The extension '{EXTENSION_ID}' holds plain values, not "
        f"{type(value).__name__}: {value!r}"
    )


class SbmlsimExtension(ExtensionConfig):
    """What PEtab v2 does not express about an `sbmlsim` fit.

    PEtab says that an extension which changes the mathematical interpretation
    of a problem must be `required`, and that a tool must reject a problem
    which requires an extension it does not know but may ignore one which is
    not required (PEtab v2, extensions). The settings this extension carries,
    i.e. the residual, the loss function, the weighting and the state a
    measurement at the time of a change is compared with (`data_at_change`),
    are the objective `sbmlsim` optimizes, so a problem which is read without
    them is fitted with a different objective on the same data. It is
    therefore `required`, and a tool which does not know `sbmlsim` has to say
    so instead of fitting the problem differently without telling anyone.

    `to_petab(..., required_extension=False)` writes it as not required, which
    is what a problem meant for other tools wants: they read the tables and
    optimize the objective PEtab defines.

    The extension is built of plain values (`plain`): an enum member is its
    value and a numpy number a number of python, so the YAML of the problem
    can be written.

    Attributes:
        version: version of the extension.
        required: whether a tool needs the extension to interpret the problem,
            `True` because the settings it carries are the objective of the fit.
        opid: id of the optimization problem.
        settings: the `FitSettings` of the fit as a dictionary.
        parameters: unit, start value and, when set, the scale of every fit
            parameter which is no element of a network.
        observables: the fit mapping behind every observable, keyed by the fit
            mapping (an observable measured in several experiments is one
            observable of several fit mappings): the observable, its kind, the
            weight of the curve, the units of the data, the experiment and the
            task it belongs to, the metadata of the curve and, for a mapping
            weighted by the counts of its rows, the count of every
            measurement (`counts`), and for a curve which starts before its
            data the start of its curve (`start`, `FitMapping.start`).
        experiments: the `Simulation` behind every PEtab experiment as its
            dictionary (`simulation`), i.e. the changes with their units and
            the output, and the fit mapping collection it belongs to.
        collections: the `FitMappingCollection` objects of the fit, i.e. the id
            of the collection, the simulation experiment class its mappings
            come from and what the fit does with them.
        models: the settings of the integrator per model.
        inputs: the formula of an input of a network for the simulations
            without a formula of their own, in the math of PEtab, by the id
            of the input. The conditions of these experiments repeat it, see
            `sbmlsim.fit.petab_v2.sciml_export`.
        gaps: what this export lost, see `sbmlsim.fit.petab_v2.gaps`.
        role: what the problem is of its fit, see `ProblemRole`: `fit`, the
            whole fit with every kind of data, `training`, the data the fit
            optimizes, or `validation`, the validation data at the fixed values
            of the parameters of the fit. The parameter table of a validation
            problem marks the parameters of the fit as not estimated
            (`estimate=false`), whose rows are `parameters` of the extension,
            and `sbmlsim` reads them as the parameters of the fit at these
            values and the validation data as the data of the objective, so
            the cost and the log-likelihood of the problem which is read are
            the ones of the validation data.
        skipped: the fit mappings of the fit which the export left out, by the
            unsupported gap which kept them out (`unsupported="skip"`, see
            `sbmlsim.fit.petab_v2.gaps.MAPPING_GAPS`), as
            `<experiment>.<mapping>`; empty for an export of every mapping.
        prior_correlation: the correlation of the priors of the parameters as
            the dictionary of its `Covariance`, by the ids of the parameters,
            see `sbmlsim.fit.priors`; `None` for independent priors.
        draw_seed: the seed of the draws of distrib of the models,
            `OptimizationProblem.draw_seed`, which `sbmlsim` reads back and
            gives sbmlsim-core as the `seed` of the problem: the experiment
            `i` of the problem (the simulation `i` of the fit) draws from
            `child_seed(draw_seed, i)`. `None` for a problem without draws.
    """

    version: str = EXTENSION_VERSION
    required: bool = True

    opid: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    observables: dict[str, dict[str, Any]] = Field(default_factory=dict)
    experiments: dict[str, dict[str, Any]] = Field(default_factory=dict)
    collections: dict[str, dict[str, Any]] = Field(default_factory=dict)
    models: dict[str, dict[str, Any]] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(default_factory=dict)
    gaps: list[dict[str, Any]] = Field(default_factory=list)
    role: str = "fit"
    skipped: dict[str, list[str]] = Field(default_factory=dict)
    prior_correlation: dict[str, Any] | None = None
    draw_seed: int | None = None

    @field_validator("*", mode="before")
    @classmethod
    def _plain(cls, value: Any) -> Any:
        """Build the extension of plain values, which the YAML writes, see `plain`."""
        return plain(value)

    @field_validator("draw_seed")
    @classmethod
    def _draw_seed(cls, value: int | None) -> int | None:
        """Check the draw seed as the seed of a simulation, an integer in `[0, 2^64)`."""
        return check_seed(value)


def _read(data: Mapping[str, Any]) -> SbmlsimExtension:
    """Read the block of the extension of the YAML of a problem.

    Raises:
        ValueError: for an extension of another version than
            `EXTENSION_VERSION`.
    """
    read = SbmlsimExtension(**data)
    if read.version != EXTENSION_VERSION:
        raise ValueError(
            f"The extension '{EXTENSION_ID}' of the problem is of version "
            f"'{read.version}', this version of sbmlsim reads "
            f"'{EXTENSION_VERSION}': export the problem again."
        )
    return read


def extension_of(config: Any) -> SbmlsimExtension | None:
    """Get the `sbmlsim` extension of a PEtab problem configuration.

    Args:
        config: `ProblemConfig` of a PEtab v2 problem, `None` if the problem
            was not read from a YAML file.

    Returns:
        The extension, or `None` if the problem does not carry one.

    Raises:
        ValueError: for an extension of another version than
            `EXTENSION_VERSION`, e.g. one of sbmlsim 0.59 (0.6.0), which this
            version does not read: export the problem again.
    """
    extensions = getattr(config, "extensions", None)
    if not extensions:
        return None
    extension = extensions.get(EXTENSION_ID)
    if extension is None:
        return None
    if isinstance(extension, SbmlsimExtension):
        return extension
    # the generic `ExtensionConfig` of a problem which was read from the YAML
    data = extension.model_dump() if hasattr(extension, "model_dump") else extension
    return _read(data)


def draw_seed_of(yaml_file: str | os.PathLike[str]) -> int | None:
    """Get the draw seed of the extension of a problem, without reading its tables.

    sbmlsim-core reads the extension `sbmlsim` itself, except the draw seed,
    which it takes as the `seed` of the problem, see
    `sbmlsim.fit.petab_v2.core.read_problem`.

    Args:
        yaml_file: the YAML file of the problem.

    Returns:
        `SbmlsimExtension.draw_seed`, `None` for a problem without the
        extension or without draws.

    Raises:
        ValueError: for an extension of another version than
            `EXTENSION_VERSION`, or a draw seed which is no integer in
            `[0, 2^64)`.
    """
    config = yaml.safe_load(Path(yaml_file).read_text(encoding="utf-8")) or {}
    block = (config.get("extensions") or {}).get(EXTENSION_ID)
    if block is None:
        return None
    return _read(block).draw_seed


def sciml_installed() -> bool:
    """Check whether the extra `sciml-authoring` is installed, i.e. `petab_sciml`."""
    return importlib.util.find_spec("petab_sciml") is not None


def known_extensions() -> frozenset[str]:
    """Get the extensions the reader interprets in this environment.

    Returns:
        `KNOWN_EXTENSIONS`, and the extension of PEtab SciML when the extra
        `sciml-authoring` is installed.
    """
    if sciml_installed():
        return KNOWN_EXTENSIONS | {SCIML_EXTENSION_ID}
    return KNOWN_EXTENSIONS


def check_extensions(
    extensions: Mapping[str, Any] | None,
    known: Collection[str] | None = None,
) -> list[str]:
    """Check the extensions of a problem against the ones the reader knows.

    PEtab says that a tool must reject a problem which requires an extension
    it does not know and may ignore an extension which is not required (PEtab
    v2, extensions). A block without `required` is read as required, which is
    the safe reading of a block that does not say.

    Args:
        extensions: the blocks of the problem by the id of the extension, as
            the dictionaries of the YAML or as the `ExtensionConfig` objects
            of a problem which was read, `None` for a problem without
            extensions.
        known: ids of the extensions the reader interprets,
            `known_extensions` by default.

    Returns:
        The ids of the extensions which are to be ignored, i.e. the ones
        which are not known and not required, in the order of the problem.
        The reader logs them.

    Raises:
        ImportError: if the problem requires the extension of PEtab SciML
            and the extra `sciml-authoring` is not installed. The message names the
            extra.
        ValueError: if the problem requires an extension which is not known.
    """
    if known is None:
        known = known_extensions()
    required: list[str] = []
    ignored: list[str] = []
    for extension_id, block in (extensions or {}).items():
        if extension_id in known:
            continue
        if isinstance(block, Mapping):
            is_required = block.get("required", True)
        else:
            is_required = getattr(block, "required", True)
        if is_required:
            required.append(extension_id)
        else:
            ignored.append(extension_id)

    if SCIML_EXTENSION_ID in required:
        raise ImportError(
            f"The PEtab problem requires the extension '{SCIML_EXTENSION_ID}', "
            f"i.e. it is a problem of PEtab SciML with neural networks. "
            f"`sbmlsim` reads it with the package 'petab_sciml', which is "
            f"installed with the extra 'sciml-authoring': {SCIML_EXTRA}"
        )
    if required:
        raise ValueError(
            f"The PEtab problem requires the extensions '{', '.join(required)}', "
            f"which `sbmlsim` does not know (it knows '{', '.join(sorted(known))}'). "
            f"A required extension changes the mathematical interpretation of a "
            f"problem, so the problem cannot be read without it."
        )
    return ignored
